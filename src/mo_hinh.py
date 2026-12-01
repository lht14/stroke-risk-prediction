"""5 mô hình, không gian tham số và cách dò tham số (tối đa PR-AUC trung bình trên các fold dò)."""
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from cau_hinh import SEED

KHONG_GIAN = {
    "decision_tree": {"criterion": ["gini", "entropy"], "max_depth": [4, 5, 6, 7, 8, 10, 12, 15, None],
                      "min_samples_leaf": [1, 10, 25, 50, 100, 200, 400]},
    "random_forest": {"max_depth": [8, 10, 12, 15, 20, None], "min_samples_leaf": [2, 5, 10, 20, 50, 100],
                      "max_features": ["sqrt", 0.3, 0.5], "criterion": ["gini", "entropy"]},
    "knn": {"n_neighbors": [5, 11, 25, 51, 101, 201, 401, 801], "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"]},
    "adaboost": {"max_depth": [1, 2, 3], "learning_rate": [0.05, 0.1, 0.3, 0.5, 1.0],
                 "n_estimators": [50, 100, 200, 300]},
    "stacking": {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
}
# số cấu hình lấy ngẫu nhiên; KNN và AdaBoost dò toàn bộ lưới (k và n_estimators gần như miễn phí)
SO_CAU_HINH = {"decision_tree": 40, "random_forest": 12}


def tao_mo_hinh(ten, ts, cost_sensitive, n_jobs=-1):
    cw = "balanced" if cost_sensitive else None
    if ten == "decision_tree":
        return DecisionTreeClassifier(class_weight=cw, random_state=SEED, **ts)
    if ten == "random_forest":
        return RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=n_jobs, random_state=SEED, **ts)
    if ten == "knn":  # không hỗ trợ trọng số lớp
        return KNeighborsClassifier(algorithm="brute", n_jobs=n_jobs, **ts)
    if ten == "adaboost":
        cay = DecisionTreeClassifier(max_depth=ts["max_depth"], random_state=SEED)
        return AdaBoostClassifier(estimator=cay, learning_rate=ts["learning_rate"],
                                  n_estimators=ts["n_estimators"], random_state=SEED)
    raise ValueError(ten)


def huan_luyen(ten, ts, cost_sensitive, X, y, n_jobs=-1):
    model = tao_mo_hinh(ten, ts, cost_sensitive, n_jobs)
    if ten == "adaboost" and cost_sensitive:
        return model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return model.fit(X, y)


def xac_suat(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def tao_meta(C, cost_sensitive):
    return LogisticRegression(C=C, max_iter=1000, class_weight="balanced" if cost_sensitive else None,
                              random_state=SEED)


# ---------------------------------------------------------------- dò tham số
def _diem_knn(X, y, Xv, yv):
    """Điểm cả lưới KNN trên 1 fold: mỗi metric chỉ tìm láng giềng một lần với k lớn nhất."""
    luoi, diem = KHONG_GIAN["knn"], []
    ks = [k for k in luoi["n_neighbors"] if k <= len(X)]
    for metric in luoi["metric"]:
        nn = NearestNeighbors(n_neighbors=max(ks), metric=metric, algorithm="brute", n_jobs=-1).fit(X)
        tu_so = {(k, w): [] for k in ks for w in luoi["weights"]}
        for s in range(0, len(Xv), 5000):  # theo lô để tiết kiệm RAM
            d, idx = nn.kneighbors(Xv[s:s + 5000])
            lop = y[idx].astype(np.float32)
            for k in ks:
                tu_so[(k, "uniform")].append(lop[:, :k].mean(1))
                dk = d[:, :k]
                co_0 = (dk == 0).any(1, keepdims=True)  # giống sklearn: có láng giềng trùng thì chỉ tính chúng
                w = np.where(co_0, dk == 0, 1 / np.where(dk == 0, 1, dk))
                tu_so[(k, "distance")].append((w * lop[:, :k]).sum(1) / w.sum(1))
        for (k, w), p in tu_so.items():
            diem.append(({"n_neighbors": k, "weights": w, "metric": metric},
                         average_precision_score(yv, np.concatenate(p))))
    return diem


def _diem_adaboost(md, lr, cost_sensitive, X, y, Xv, yv):
    """Huấn luyện một lần với n_estimators lớn nhất rồi lấy điểm tại các mốc nhỏ hơn."""
    moc = KHONG_GIAN["adaboost"]["n_estimators"]
    model = huan_luyen("adaboost", {"max_depth": md, "learning_rate": lr, "n_estimators": max(moc)},
                       cost_sensitive, X, y)
    cot, diem, p = list(model.classes_).index(1), [], None
    for i, pp in enumerate(model.staged_predict_proba(Xv), 1):
        if i in moc:
            p = pp[:, cot]
            diem.append(({"max_depth": md, "learning_rate": lr, "n_estimators": i}, average_precision_score(yv, p)))
    return diem


def do_tham_so(ten, cost_sensitive, folds, n_jobs=-1):
    """`folds`: hàm trả về lần lượt (X, y, X_kiểm_định, y_kiểm_định). Trả về (tham số tốt nhất, bảng điểm)."""
    diem = {}
    for f, (X, y, Xv, yv) in enumerate(folds()):
        if ten == "knn":
            kq = _diem_knn(X, y, Xv, yv)
        elif ten == "adaboost":
            luoi = KHONG_GIAN[ten]
            kq = sum(Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_diem_adaboost)(md, lr, cost_sensitive, X, y, Xv, yv)
                for md in luoi["max_depth"] for lr in luoi["learning_rate"]), [])
        else:
            ds = list(ParameterSampler(KHONG_GIAN[ten], SO_CAU_HINH[ten], random_state=SEED))

            def mot(ts, nj):
                model = huan_luyen(ten, ts, cost_sensitive, X, y, nj)
                return ts, average_precision_score(yv, xac_suat(model, Xv))
            if ten == "decision_tree":
                kq = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(mot)(ts, 1) for ts in ds)
            else:
                kq = [mot(ts, n_jobs) for ts in ds]
        for ts, d in kq:
            diem.setdefault(tuple(sorted(ts.items(), key=lambda t: t[0])), []).append(float(d))
        print(f"      dò {ten}: xong fold {f + 1}", flush=True)
    so_fold = max(len(v) for v in diem.values())
    bang = [{**dict(k), "PR_AUC_mean": float(np.mean(v)), "PR_AUC_std": float(np.std(v))}
            for k, v in diem.items() if len(v) == so_fold]
    bang.sort(key=lambda r: -r["PR_AUC_mean"])
    tot = {k: v for k, v in bang[0].items() if not k.startswith("PR_AUC")}
    return tot, bang


def do_meta(P_oof, y, fold_id, cost_sensitive):
    """Chọn C của meta-model bằng CV trên xác suất out-of-fold; trả về (C, bảng, OOF của Stacking)."""
    bang, oof_tot = [], None
    for ts in ParameterGrid(KHONG_GIAN["stacking"]):
        oof, diem = np.zeros(len(y)), []
        for k in np.unique(fold_id):
            tr, va = fold_id != k, fold_id == k
            oof[va] = xac_suat(tao_meta(ts["C"], cost_sensitive).fit(P_oof[tr], y[tr]), P_oof[va])
            diem.append(average_precision_score(y[va], oof[va]))
        bang.append({**ts, "PR_AUC_mean": float(np.mean(diem)), "PR_AUC_std": float(np.std(diem))})
        if bang[-1]["PR_AUC_mean"] == max(b["PR_AUC_mean"] for b in bang):
            oof_tot, C_tot = oof, ts["C"]
    bang.sort(key=lambda r: -r["PR_AUC_mean"])
    return C_tot, bang, oof_tot

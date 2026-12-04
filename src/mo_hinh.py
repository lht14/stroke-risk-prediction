"""Mô hình, không gian tham số và cách dò tham số (tối đa PR-AUC trung bình trên các fold dò).

che_do: None (không trọng số) | "cost" (cost-sensitive, bài 4) | "focal" (Focal Loss, bài 1, chỉ mô hình torch).
Cost-sensitive: class_weight='balanced' (w1/w0 = n0/n1, tương đương scale_pos_weight = n_neg/n_pos của bài 4) cho
DT, RF, LR, SVM, meta-LR; sample_weight balanced cho AdaBoost, GNB, HistGB; scale_pos_weight cho XGBoost, LightGBM;
auto_class_weights='Balanced' cho CatBoost; pos_weight cho MLP. KNN không nhận trọng số (N/A).
"""
import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from cau_hinh import FOCAL_ALPHA, FOCAL_GAMMA, MLP_BAI_1, MO_HINH_TORCH, SEED, TABNET_BAI_1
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
    "xgboost": {"n_estimators": [200, 400, 800], "max_depth": [3, 4, 6, 8], "learning_rate": [0.03, 0.1],
                "subsample": [0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 5, 20]},
    "logistic_regression": {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
    "elastic_net": {"C": [0.01, 0.1, 1.0, 10.0], "l1_ratio": [0.1, 0.5, 0.9]},
    "linear_svm": {"C": [0.001, 0.01, 0.1, 1.0]},
    "lightgbm": {"n_estimators": [200, 400, 800], "num_leaves": [15, 31, 63, 127], "learning_rate": [0.03, 0.1],
                 "min_child_samples": [20, 50, 100], "subsample": [0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0]},
    "catboost": {"iterations": [300, 600], "depth": [4, 6, 8], "learning_rate": [0.03, 0.1], "l2_leaf_reg": [1, 3, 10]},
    "gaussian_nb": {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]},
    "gradient_boosting": {"learning_rate": [0.03, 0.1], "max_iter": [200, 400], "max_leaf_nodes": [15, 31, 63],
                          "min_samples_leaf": [20, 100], "l2_regularization": [0.0, 1.0]},
    # mlp ở đây là MLP của bài 4 (cost-sensitive, bài không công bố tham số → quy trình dò chung của nhóm);
    # MLP/TabNet của bài 1 (focal) dùng cấu hình cố định bài công bố, xem khong_gian()
    "mlp": {"hidden": [[64, 32], [128, 64]], "lr": [1e-3]},
    "dnn": {"hidden": [[256, 128, 64, 32]], "dropout": [0.1, 0.3], "lr": [1e-3, 3e-4]},
    "cnn_1d": {"channels": [[32, 64]], "dropout": [0.1, 0.3], "lr": [1e-3, 3e-4]},
    "tabnet": {"n_steps": [3], "lr": [2e-2]},  # mặc định pytorch-tabnet (chỉ dùng nếu không phải focal)
}
# số cấu hình lấy ngẫu nhiên; mô hình không có ở đây thì dò toàn bộ lưới
SO_CAU_HINH = {"decision_tree": 40, "random_forest": 12, "xgboost": 12, "lightgbm": 12, "catboost": 8,
               "gradient_boosting": 10}


def khong_gian(ten, che_do, bai_1=False):
    """Không gian dò. Bài 1 (focal, hoặc bai_1 = True cho baseline MLP BCE của ma trận): một cấu hình cố định theo
    bài (MLP/TabNet bài công bố; focal thêm α = 0,25, γ = 2); vẫn chạy 3 fold dò để chọn số epoch."""
    if (che_do == "focal" or bai_1) and ten in ("mlp", "tabnet"):
        co_dinh = dict(MLP_BAI_1 if ten == "mlp" else TABNET_BAI_1)
        if che_do == "focal":
            co_dinh.update(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
        return {k: [v] for k, v in co_dinh.items()}
    return dict(KHONG_GIAN[ten])


def danh_sach_cau_hinh(ten, che_do, bai_1=False):
    kg = khong_gian(ten, che_do, bai_1)
    if ten in SO_CAU_HINH:
        return list(ParameterSampler(kg, SO_CAU_HINH[ten], random_state=SEED))
    return list(ParameterGrid(kg))


def _ty_le(y):
    return float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)


def tao_mo_hinh(ten, ts, che_do, n_jobs=-1, y=None):
    cost = che_do == "cost"
    cw = "balanced" if cost else None
    if ten in MO_HINH_TORCH:
        from mo_hinh_torch import tao_mo_hinh_torch
        return tao_mo_hinh_torch(ten, ts, che_do)
    if che_do == "focal":
        raise ValueError(f"Focal Loss không áp dụng cho {ten}")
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
    if ten == "logistic_regression":
        return LogisticRegression(C=ts["C"], class_weight=cw, max_iter=2000, random_state=SEED)
    if ten == "elastic_net":  # sklearn 1.9: penalty đã deprecated, elastic net = saga + l1_ratio ∈ (0, 1)
        return LogisticRegression(C=ts["C"], l1_ratio=ts["l1_ratio"], solver="saga", class_weight=cw,
                                  max_iter=1000, tol=1e-3, random_state=SEED)
    if ten == "linear_svm":  # SVM kernel tuyến tính + hiệu chỉnh sigmoid để có xác suất cho PR-AUC
        svm = LinearSVC(C=ts["C"], class_weight=cw, dual="auto", max_iter=5000, random_state=SEED)
        return CalibratedClassifierCV(svm, method="sigmoid", cv=3, n_jobs=min(3, n_jobs) if n_jobs > 0 else 3)
    if ten == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method="hist", scale_pos_weight=_ty_le(y) if cost else 1.0, n_jobs=n_jobs,
                             random_state=SEED, eval_metric="aucpr", **ts)
    if ten == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(subsample_freq=1, scale_pos_weight=_ty_le(y) if cost else 1.0, n_jobs=n_jobs,
                              random_state=SEED, verbose=-1, **ts)
    if ten == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(auto_class_weights="Balanced" if cost else None, random_seed=SEED, verbose=0,
                                  thread_count=n_jobs, allow_writing_files=False, **ts)
    if ten == "gaussian_nb":
        return GaussianNB(**ts)
    if ten == "gradient_boosting":  # lệch: HistGradientBoosting thay GradientBoostingClassifier để chạy được 190k+ dòng
        return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **ts)
    raise ValueError(ten)


def huan_luyen(ten, ts, che_do, X, y, n_jobs=-1, Xv=None, yv=None):
    """Xv, yv chỉ dùng cho early stopping của mô hình torch (khi dò tham số)."""
    model = tao_mo_hinh(ten, ts, che_do, n_jobs, y)
    if ten in MO_HINH_TORCH:
        return model.fit(X, y, Xv, yv)
    if che_do == "cost" and ten in ("adaboost", "gaussian_nb", "gradient_boosting"):
        return model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return model.fit(X, y)


def xac_suat(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def tao_meta(C, che_do):
    return LogisticRegression(C=C, max_iter=1000, class_weight="balanced" if che_do == "cost" else None,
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
                         average_precision_score(yv, np.concatenate(p)), None))
    return diem


def _diem_adaboost(md, lr, che_do, X, y, Xv, yv):
    """Huấn luyện một lần với n_estimators lớn nhất rồi lấy điểm tại các mốc nhỏ hơn."""
    moc = KHONG_GIAN["adaboost"]["n_estimators"]
    model = huan_luyen("adaboost", {"max_depth": md, "learning_rate": lr, "n_estimators": max(moc)}, che_do, X, y)
    cot, diem = list(model.classes_).index(1), []
    for i, pp in enumerate(model.staged_predict_proba(Xv), 1):
        if i in moc:
            diem.append(({"max_depth": md, "learning_rate": lr, "n_estimators": i},
                         average_precision_score(yv, pp[:, cot]), None))
    return diem


def do_tham_so(ten, che_do, folds, n_jobs=-1, bai_1=False):
    """`folds`: hàm trả về lần lượt (X, y, X_kiểm_định, y_kiểm_định). Trả về (tham số tốt nhất, bảng điểm).

    Mô hình torch: điểm là PR-AUC tốt nhất khi early stopping; tham số tốt nhất có thêm n_epochs = trung vị số
    epoch tốt nhất trên các fold dò, dùng cho CV và huấn luyện toàn bộ.
    """
    diem, ts_theo_khoa = {}, {}
    for f, (X, y, Xv, yv) in enumerate(folds()):
        if ten == "knn":
            kq = _diem_knn(X, y, Xv, yv)
        elif ten == "adaboost":
            luoi = KHONG_GIAN[ten]
            kq = sum(Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_diem_adaboost)(md, lr, che_do, X, y, Xv, yv)
                for md in luoi["max_depth"] for lr in luoi["learning_rate"]), [])
        else:
            ds = danh_sach_cau_hinh(ten, che_do, bai_1)

            def mot(ts, nj):
                if ten in MO_HINH_TORCH:
                    m = huan_luyen(ten, ts, che_do, X, y, nj, Xv, yv)
                    return ts, m.best_score_, m.best_epoch_
                model = huan_luyen(ten, ts, che_do, X, y, nj)
                return ts, average_precision_score(yv, xac_suat(model, Xv)), None
            if ten == "decision_tree":
                kq = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(mot)(ts, 1) for ts in ds)
            else:
                kq = [mot(ts, n_jobs) for ts in ds]
        for ts, d, ep in kq:
            khoa = json.dumps(ts, sort_keys=True)
            ts_theo_khoa[khoa] = ts
            diem.setdefault(khoa, []).append((float(d), ep))
        print(f"      dò {ten}: xong fold {f + 1}", flush=True)
    so_fold = max(len(v) for v in diem.values())
    bang = []
    for k, v in diem.items():
        if len(v) != so_fold:
            continue
        d = [a for a, _ in v]
        dong = {**ts_theo_khoa[k], "PR_AUC_mean": float(np.mean(d)), "PR_AUC_std": float(np.std(d))}
        if v[0][1] is not None:
            dong["best_epochs"] = [int(e) for _, e in v]
        bang.append(dong)
    bang.sort(key=lambda r: -r["PR_AUC_mean"])
    tot = {k: v for k, v in bang[0].items() if not k.startswith("PR_AUC") and k != "best_epochs"}
    if "best_epochs" in bang[0]:
        tot["n_epochs"] = int(max(1, round(float(np.median(bang[0]["best_epochs"])))))
    return tot, bang


def do_meta(P_oof, y, fold_id, che_do):
    """Chọn C của meta-model bằng CV trên xác suất out-of-fold; trả về (C, bảng, OOF của Stacking)."""
    bang, oof_tot = [], None
    for ts in ParameterGrid(KHONG_GIAN["stacking"]):
        oof, diem = np.zeros(len(y)), []
        for k in np.unique(fold_id):
            tr, va = fold_id != k, fold_id == k
            oof[va] = xac_suat(tao_meta(ts["C"], che_do).fit(P_oof[tr], y[tr]), P_oof[va])
            diem.append(average_precision_score(y[va], oof[va]))
        bang.append({**ts, "PR_AUC_mean": float(np.mean(diem)), "PR_AUC_std": float(np.std(diem))})
        if bang[-1]["PR_AUC_mean"] == max(b["PR_AUC_mean"] for b in bang):
            oof_tot, C_tot = oof, ts["C"]
    bang.sort(key=lambda r: -r["PR_AUC_mean"])
    return C_tot, bang, oof_tot

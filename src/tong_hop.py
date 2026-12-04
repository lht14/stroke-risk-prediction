"""Gộp kết quả v1 (results/mo_hinh_can_bang) và v2 (results/balancing_v2) thành bảng, ma trận 4 trường hợp,
khoảng tin cậy bootstrap ghép cặp và biểu đồ (chạy sau khi chép đủ các thư mục kết quả về một máy).

    python src/tong_hop.py
    python src/tong_hop.py --v2-dir results/smoke_test --no-v1 --bootstrap 200     # thử trên kết quả chạy thử

Ghi vào <v2-dir>/summary/: results.csv, four_case_table.csv, four_case_deltas.csv, bootstrap_ci.csv, figures/.
Bốn trường hợp (cùng fold, cùng val/test, cùng SEED → so sánh theo cặp):
    TH1 raw + no_balancing, TH2 enriched + no_balancing, TH3 raw + kỹ thuật, TH4 enriched + kỹ thuật.
    làm giàu = TH2 − TH1; cân bằng = TH3 − TH1; tương tác = (TH4 − TH3) − (TH2 − TH1).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cau_hinh import BI_DANH, KY_THUAT, MO_HINH, MO_HINH_CHUNG, OUT_DIR, OUT_DIR_V2, SEED, TEST_PATH, TARGET

HIEU_SO = {"lam_giau": "Làm giàu (TH2 − TH1)", "can_bang": "Cân bằng (TH3 − TH1)",
           "tuong_tac": "Tương tác ((TH4 − TH3) − (TH2 − TH1))"}
CHI_SO = ["cv_PR_AUC_mean", "test_PR_AUC", "test_ROC_AUC", "test_Recall_at_P10", "test_F2_ngval",
          "test_Recall_ngval", "test_Precision_ngval"]


def doc(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hang(kq, phien_ban, nhom, fs):
    """Một dòng bảng tổng hợp từ file kết quả của một (kỹ thuật, mô hình)."""
    kt = BI_DANH.get(kq["ky_thuat"], kq["ky_thuat"])
    r = {"phien_ban": phien_ban, "nhom_mo_hinh": nhom, "feature_set": fs, "ky_thuat_khoa": kt,
         "mo_hinh_khoa": kq["mo_hinh"], "ky_thuat": KY_THUAT.get(kt, kt) + (" (v1)" if phien_ban == "v1" else ""),
         "mo_hinh": MO_HINH[kq["mo_hinh"]], "trang_thai": "N/A" if kq["na"] else "ok"}
    if kq["na"] or "cv" not in kq:
        return r
    for m in ("PR_AUC", "ROC_AUC", "Recall_at_P10", "F1_macro"):
        v = [c[m] for c in kq["cv"]]
        r[f"cv_{m}_mean"], r[f"cv_{m}_std"] = np.mean(v), np.std(v, ddof=1)
    for t in ("val", "test"):
        r.update({f"{t}_{m}": kq[t][m] for m in ("PR_AUC", "ROC_AUC", "Recall_at_P10")})
        for loai, hau_to in [("nguong_0.5", "ng0.5"), ("nguong_val", "ngval")]:
            r.update({f"{t}_{m}_{hau_to}": v for m, v in kq[t][loai].items()})
    r["thoi_gian_phut"] = kq["thoi_gian_s"] / 60
    r["tham_so"] = json.dumps(kq["tham_so"], ensure_ascii=False)
    return r


# ------------------------------------------------------------------ bootstrap ghép cặp
def ap_trong_so(y, s, W):
    """Average precision (đúng công thức sklearn, có xử lý điểm hòa) cho mỗi hàng trọng số của W (B × n)."""
    thu_tu = np.argsort(-s, kind="mergesort")
    ys, ss = y[thu_tu], s[thu_tu]
    cuoi = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]  # vị trí cuối mỗi nhóm điểm hòa
    Ws = W[:, thu_tu]
    tp = np.cumsum(Ws * ys, axis=1)[:, cuoi]
    fp = np.cumsum(Ws * (1 - ys), axis=1)[:, cuoi]
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / np.maximum(tp[:, -1:], 1e-12)
    return (np.diff(np.c_[np.zeros(len(W)), rec], axis=1) * prec).sum(1)


def bootstrap_ap(y, diem, B=2000, seed=SEED, lo=200):
    """Ma trận B × len(diem) PR-AUC trên CÙNG các mẫu bootstrap của tập test (ghép cặp)."""
    rng = np.random.default_rng(seed)
    n, out = len(y), []
    for s in range(0, B, lo):
        W = rng.multinomial(n, np.full(n, 1 / n), size=min(lo, B - s)).astype(float)
        out.append(np.column_stack([ap_trong_so(y, d, W) for d in diem]))
    return np.vstack(out)


# ------------------------------------------------------------------ kiểm tra cấu hình
def kiem_tra_nhat_quan(v2):
    """Cảnh báo nếu các kết quả v2 khác commit, folds.csv, train_clean.csv hoặc manifest của cùng kỹ thuật."""
    cfg = {}
    for p in v2.glob("*/*/run_config.json"):
        cfg[f"{p.parent.parent.name}/{p.parent.name}"] = doc(p)["config"]
    if not cfg:
        return
    for k in ("git_commit", "folds_sha256", "train_clean_sha256", "sample"):
        gt = {}
        for ten, c in cfg.items():
            gt.setdefault(str(c.get(k)), []).append(ten)
        if len(gt) > 1:
            print(f"⚠️ Các kết quả dùng {k} khác nhau:\n" + "\n".join(f"   {v[:12]}…: {sorted(t)}" for v, t in gt.items()))
    theo_kt = {}
    for ten, c in cfg.items():
        if c.get("balanced_manifest_sha256"):
            theo_kt.setdefault(c["technique"], {}).setdefault(c["balanced_manifest_sha256"], []).append(ten)
    for kt, gt in theo_kt.items():
        if len(gt) > 1:
            print(f"⚠️ {kt}: các bộ đặc trưng / nhóm mô hình dùng manifest dữ liệu khác nhau: {gt}")
    if any(c.get("inline") for c in cfg.values()):
        print("⚠️ Có kết quả chạy với --inline (chế độ kiểm thử), không phải đọc từ data/balanced.")


# ------------------------------------------------------------------ biểu đồ
def ve_heatmap(hm, chu, tieu_de, path, cmap="YlGn", tam=None):
    fig, ax = plt.subplots(figsize=(1.6 * hm.shape[1] + 3, 0.55 * hm.shape[0] + 2))
    v = np.ma.masked_invalid(hm.to_numpy(dtype=float))
    kw = {}
    if tam is not None and v.count():
        m = float(np.abs(v).max()) or 1.0
        kw = {"vmin": -m, "vmax": m}
    im = ax.imshow(v, cmap=cmap, aspect="auto", **kw)
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            r, g, b, _ = im.cmap(im.norm(v[i, j])) if not np.ma.is_masked(v[i, j]) else (1, 1, 1, 1)
            mau = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"  # chữ trắng trên ô tối
            ax.text(j, i, chu.iloc[i, j], ha="center", va="center", fontsize=8, color=mau)
    ax.set_xticks(range(hm.shape[1]), hm.columns, rotation=20, ha="right")
    ax.set_yticks(range(hm.shape[0]), hm.index)
    ax.set_title(tieu_de)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ve_cot_nhom(bang, nhom_x, nhom_mau, cot, tieu_de, path):
    hm = bang.pivot_table(index=nhom_x, columns=nhom_mau, values=cot, aggfunc="first")
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(hm)), 4.5))
    hm.plot.bar(ax=ax, rot=15, width=0.8)
    ax.set_ylabel(cot)
    ax.set_title(tieu_de)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ ma trận 4 trường hợp
def ma_tran_4(v2, bang, y_test, B, d):
    chung = bang[(bang["phien_ban"] == "v2") & (bang["nhom_mo_hinh"] == "chung") & (bang["trang_thai"] == "ok")]
    mo_hinh = [m for m in MO_HINH_CHUNG + ["mlp"] if m in set(chung["mo_hinh_khoa"])]
    tra = {(r.feature_set, r.ky_thuat_khoa, r.mo_hinh_khoa): r for r in chung.itertuples()}
    bang4, hieu, ci = [], [], []
    for kt in KY_THUAT:
        if kt == "no_balancing":
            continue
        for m in mo_hinh:
            ca = {"TH1": ("raw", "no_balancing"), "TH2": ("enriched", "no_balancing"), "TH3": ("raw", kt),
                  "TH4": ("enriched", kt)}
            co = {k: tra.get((fs, k2, m)) for k, (fs, k2) in ca.items()}
            for k, r in co.items():
                if r is not None:
                    bang4.append({"ky_thuat_khoa": kt, "mo_hinh_khoa": m, "truong_hop": k, "feature_set": ca[k][0],
                                  "ky_thuat_ca": ca[k][1], **{c: getattr(r, c) for c in CHI_SO + ["cv_PR_AUC_std"]}})
            if any(r is None for r in co.values()):
                continue
            dong = {"ky_thuat_khoa": kt, "ky_thuat": KY_THUAT[kt], "mo_hinh_khoa": m, "mo_hinh": MO_HINH[m]}
            for c in CHI_SO:
                v = {k: getattr(r, c) for k, r in co.items()}
                dong.update({f"{k}_{c}": v[k] for k in v})
                dong[f"lam_giau_{c}"] = v["TH2"] - v["TH1"]
                dong[f"can_bang_{c}"] = v["TH3"] - v["TH1"]
                dong[f"tuong_tac_{c}"] = (v["TH4"] - v["TH3"]) - (v["TH2"] - v["TH1"])
            hieu.append(dong)
            p = [np.load(v2 / ca[k][0] / ca[k][1] / f"{m}.npz")["test"] for k in ("TH1", "TH2", "TH3", "TH4")]
            A = bootstrap_ap(y_test, p, B)
            mau = {"lam_giau": A[:, 1] - A[:, 0], "can_bang": A[:, 2] - A[:, 0],
                   "tuong_tac": (A[:, 3] - A[:, 2]) - (A[:, 1] - A[:, 0])}
            for ten, s in mau.items():
                lo_, hi_ = np.percentile(s, [2.5, 97.5])
                ci.append({"ky_thuat_khoa": kt, "mo_hinh_khoa": m, "hieu_so": ten,
                           "uoc_luong": dong[f"{ten}_test_PR_AUC"], "ci_2.5": lo_, "ci_97.5": hi_,
                           "ci_chua_0": bool(lo_ <= 0 <= hi_), "B": B})
    bang4, hieu, ci = pd.DataFrame(bang4), pd.DataFrame(hieu), pd.DataFrame(ci)
    bang4.to_csv(d / "four_case_table.csv", index=False, encoding="utf-8-sig")
    hieu.to_csv(d / "four_case_deltas.csv", index=False, encoding="utf-8-sig")
    ci.to_csv(d / "bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    if len(bang4):
        for kt, g in bang4.groupby("ky_thuat_khoa"):
            if not g["truong_hop"].isin(["TH3", "TH4"]).any():
                continue
            g = g.assign(mo_hinh=g["mo_hinh_khoa"].map(MO_HINH))
            ve_cot_nhom(g, "mo_hinh", "truong_hop", "test_PR_AUC", f"{KY_THUAT[kt]}: PR-AUC test theo 4 trường hợp",
                        d / "figures" / f"four_case_{kt}.png")
    if len(ci):
        for ten, tieu_de in HIEU_SO.items():
            g = ci[ci["hieu_so"] == ten].assign(ky_thuat=lambda x: x["ky_thuat_khoa"].map(KY_THUAT),
                                                mo_hinh=lambda x: x["mo_hinh_khoa"].map(MO_HINH))
            hm = g.pivot(index="ky_thuat", columns="mo_hinh", values="uoc_luong")
            sao = g.assign(chu=[f"{u:+.3f}{'' if c else '*'}" for u, c in zip(g["uoc_luong"], g["ci_chua_0"])]) \
                .pivot(index="ky_thuat", columns="mo_hinh", values="chu").reindex_like(hm).fillna("")
            ve_heatmap(hm, sao, f"Hiệu số PR-AUC test – {tieu_de}\n(* = KTC 95% bootstrap không chứa 0)",
                       d / "figures" / f"delta_{ten}.png", cmap="RdBu", tam=0)
    return hieu, ci


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Gộp kết quả v1 và v2, ma trận 4 trường hợp, bootstrap.")
    ap.add_argument("--v1-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--v2-dir", type=Path, default=OUT_DIR_V2)
    ap.add_argument("--no-v1", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    rows = []
    if not a.no_v1:
        for p in sorted(a.v1_dir.glob("*/*.json")):
            if p.stem in MO_HINH and not p.stem.endswith("tham_so"):
                rows.append(hang(doc(p), "v1", "chung", "enriched"))
    v2 = a.v2_dir
    kiem_tra_nhat_quan(v2)
    for thu_muc, nhom, fs in [("raw", "chung", "raw"), ("enriched", "chung", "enriched"),
                              ("paper_models", "bai_bao", "enriched")]:
        for p in sorted((v2 / thu_muc).glob("*/*.json")):
            if p.stem in MO_HINH:
                rows.append(hang(doc(p), "v2", nhom, fs))
    if not rows:
        sys.exit(f"Chưa có kết quả trong {a.v1_dir} hoặc {v2}")
    d = v2 / "summary"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    bang = pd.DataFrame(rows)
    bang["_kt"] = bang["ky_thuat_khoa"].map(list(KY_THUAT).index)
    bang["_mh"] = bang["mo_hinh_khoa"].map(list(MO_HINH).index)
    bang = bang.sort_values(["phien_ban", "nhom_mo_hinh", "feature_set", "_kt", "_mh"]).drop(columns=["_kt", "_mh"])
    bang.to_csv(d / "results.csv", index=False, encoding="utf-8-sig")

    y_test = pd.read_csv(TEST_PATH, usecols=[TARGET])[TARGET].to_numpy()
    hieu, ci = ma_tran_4(v2, bang, y_test, a.bootstrap, d)

    # v1 so với v2 (enriched, nhóm chung) cho các kỹ thuật có ở cả hai; v1 rose_tomek ≈ v2 rose_tomek_oversample
    v1 = bang[(bang["phien_ban"] == "v1") & (bang["trang_thai"] == "ok")].copy()
    v2c = bang[(bang["phien_ban"] == "v2") & (bang["nhom_mo_hinh"] == "chung") & (bang["feature_set"] == "enriched")
               & (bang["trang_thai"] == "ok")].copy()
    v1["so_sanh"] = v1["ky_thuat_khoa"].replace({"rose_tomek": "rose_tomek_oversample"})
    v2c["so_sanh"] = v2c["ky_thuat_khoa"]
    chung = sorted(set(v1["so_sanh"]) & set(v2c["so_sanh"]), key=list(KY_THUAT).index)
    for kt in chung:
        g = pd.concat([v1[v1["so_sanh"] == kt], v2c[v2c["so_sanh"] == kt]])
        ve_cot_nhom(g, "mo_hinh", "phien_ban", "test_PR_AUC", f"{KY_THUAT[kt]}: v1 so với v2 (PR-AUC test)",
                    d / "figures" / f"v1_vs_v2_{kt}.png")

    ok = bang[bang["trang_thai"] == "ok"]
    if len(ok):
        print(ok[["phien_ban", "nhom_mo_hinh", "feature_set", "ky_thuat", "mo_hinh", "cv_PR_AUC_mean", "test_PR_AUC",
                  "test_ROC_AUC", "test_Recall_at_P10", "test_F2_ngval"]].round(4).to_string(index=False))
    if len(ci):
        print("\nHiệu số PR-AUC test, KTC 95% bootstrap ghép cặp:")
        print(ci.round(4).to_string(index=False))
    print(f"Đã lưu: {d}")


if __name__ == "__main__":
    main()

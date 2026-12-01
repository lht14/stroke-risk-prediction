"""Gộp kết quả của các thành viên thành bảng và biểu đồ (chạy sau khi chép đủ các thư mục kỹ thuật về một máy).

    python src/tong_hop.py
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

from cau_hinh import KY_THUAT, MO_HINH, OUT_DIR


def doc(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hang(kq):
    """Một dòng bảng tổng hợp từ file kết quả của một (kỹ thuật, mô hình)."""
    r = {"ky_thuat": KY_THUAT[kq["ky_thuat"]], "mo_hinh": MO_HINH[kq["mo_hinh"]],
         "trang_thai": "N/A" if kq["na"] else "ok"}
    if kq["na"]:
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


def ve_heatmap(bang, cot, tieu_de, path):
    hm = bang.pivot(index="ky_thuat", columns="mo_hinh", values=cot).reindex(
        index=list(KY_THUAT.values()), columns=list(MO_HINH.values())).astype(float)
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(np.ma.masked_invalid(hm.to_numpy()), cmap="YlGn", aspect="auto")
    trung_binh = np.nanmean(hm.to_numpy())
    trang_thai = bang.set_index(["ky_thuat", "mo_hinh"])["trang_thai"]
    for i, kt in enumerate(hm.index):
        for j, mh in enumerate(hm.columns):
            v = hm.iloc[i, j]
            chu = f"{v:.3f}" if np.isfinite(v) else ("N/A" if trang_thai.get((kt, mh)) == "N/A" else "chưa chạy")
            dam = np.isfinite(v) and v > trung_binh + 0.5 * (np.nanmax(hm.to_numpy()) - trung_binh)
            ax.text(j, i, chu, ha="center", va="center", fontsize=9, color="white" if dam else "black")
    ax.set_xticks(range(len(hm.columns)), hm.columns)
    ax.set_yticks(range(len(hm.index)), hm.index)
    ax.set_title(tieu_de)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Gộp kết quả các kỹ thuật.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    out = ap.parse_args().out_dir
    rows, cau_hinh, moi_truong = [], {}, {}
    for kt in KY_THUAT:
        if (out / kt / "cau_hinh_chay.json").exists():
            c = doc(out / kt / "cau_hinh_chay.json")
            moi_truong[kt] = {k: v for k, v in c["moi_truong"].items() if k != "cpu"}
            cau_hinh[kt] = {k: v for k, v in c["cau_hinh"].items() if k not in ("ky_thuat", "ctgan_epochs")}
        for mh in MO_HINH:
            path = out / kt / f"{mh}.json"
            if path.exists():
                rows.append(hang(doc(path)))
            else:
                print(f"⚠️ Thiếu: {KY_THUAT[kt]} × {MO_HINH[mh]}")
    if not rows:
        sys.exit(f"Chưa có kết quả trong {out}")
    if len({json.dumps(v, sort_keys=True) for v in cau_hinh.values()}) > 1:
        sys.exit(f"Các kỹ thuật chạy với cấu hình khác nhau, không gộp được: {cau_hinh}")
    if len({json.dumps(v, sort_keys=True) for v in moi_truong.values()}) > 1:
        print("⚠️ Phiên bản thư viện khác nhau giữa các máy:", json.dumps(moi_truong, indent=2))

    d = out / "tong_hop"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    bang = pd.DataFrame(rows).sort_values("cv_PR_AUC_mean", ascending=False, na_position="last")
    bang.to_csv(d / "ket_qua.csv", index=False, encoding="utf-8-sig")
    cot = {"cv_PR_AUC_mean": "PR-AUC trung bình 5-fold CV", "test_PR_AUC": "PR-AUC trên test",
           "test_ROC_AUC": "ROC-AUC trên test", "test_Recall_ngval": "Recall trên test (ngưỡng chọn trên val)",
           "test_F2_ngval": "F2 trên test (ngưỡng chọn trên val)"}
    for c, tieu_de in cot.items():
        ve_heatmap(bang, c, tieu_de, d / "figures" / f"{c}.png")
    print(bang[["ky_thuat", "mo_hinh", "trang_thai", "cv_PR_AUC_mean", "val_PR_AUC", "test_PR_AUC",
                "test_Precision_ngval", "test_Recall_ngval"]].round(4).to_string(index=False))
    print(f"Đã lưu: {d}")


if __name__ == "__main__":
    main()

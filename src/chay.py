"""Chạy MỘT kỹ thuật cân bằng với đủ 5 mô hình (mỗi thành viên một kỹ thuật).

Chạy từ thư mục gốc repo:
    python src/chay.py --ky-thuat smote_nc
    python src/chay.py --ky-thuat smote_nc --sample 4000 --out-dir thu_nghiem   # thử nhanh

Kỹ thuật: khong_can_bang, cost_sensitive, rose_tomek, kmeans_smote, ctgan, smote_nc.
Bị ngắt thì chạy lại đúng lệnh cũ: mô hình và tập lấy mẫu đã xong được dùng lại.

Quy trình cho mỗi kỹ thuật:
    1. Dò tham số từng mô hình bằng 3-fold trên train (lấy mẫu lại trong từng fold), theo PR-AUC.
    2. 5-fold CV trên train với tham số tốt nhất; xác suất out-of-fold dùng cho Stacking.
    3. Huấn luyện trên toàn bộ train; chọn ngưỡng (F2) trên val; báo cáo val và test.
"""
import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold

from can_bang import can_bang
from cau_hinh import (CTGAN_EPOCHS, CV_FOLDS, KY_THUAT, MO_HINH, MO_HINH_CON, NA, OUT_DIR, RATIO, SEED, TUNE_FOLDS)
from danh_gia import do_tai_nguong, do_xep_hang, nguong_toi_uu
from dac_trung import ma_hoa, nap_du_lieu, tao_bo_ma_hoa
from mo_hinh import do_meta, do_tham_so, huan_luyen, tao_meta, xac_suat


def ghi_json(path, obj):
    tam = path.with_suffix(".tmp")  # ghi tạm rồi đổi tên để không có file dở dang khi bị ngắt
    tam.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tam, path)


def doc_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ghi_npz(path, **arrays):
    tam = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tam, **arrays)
    os.replace(tam, path)


class ThiNghiem:
    def __init__(self, ky_thuat, sample, out_dir, n_jobs, epochs):
        self.kt, self.n_jobs, self.epochs = ky_thuat, n_jobs, epochs
        self.cost = ky_thuat == "cost_sensitive"
        self.dir, self.cache = out_dir / ky_thuat, out_dir / ky_thuat / "_tam"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.kiem_tra_cau_hinh(sample)
        self.data = nap_du_lieu(sample)
        self.Xtr, self.ytr = self.data["train"]
        self.fold_do = self.chia(TUNE_FOLDS, SEED + 1)
        self.fold_cv = self.chia(CV_FOLDS, SEED)
        self.fold_id = np.zeros(len(self.ytr), dtype=int)
        for k, (_, va) in enumerate(self.fold_cv):
            self.fold_id[va] = k

    def kiem_tra_cau_hinh(self, sample):
        """Không cho trộn kết quả của hai cấu hình khác nhau trong cùng thư mục."""
        import imblearn
        ch = {"ky_thuat": self.kt, "sample": sample, "seed": SEED, "ty_le": RATIO, "cv": CV_FOLDS,
              "cv_do_tham_so": TUNE_FOLDS, "ctgan_epochs": self.epochs if self.kt == "ctgan" else None}
        path = self.dir / "cau_hinh_chay.json"
        if path.exists() and doc_json(path)["cau_hinh"] != ch:
            sys.exit(f"{path} thuộc cấu hình khác. Dùng --out-dir khác hoặc xóa thư mục {self.dir} rồi chạy lại.")
        ghi_json(path, {"cau_hinh": ch, "moi_truong": {
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "sklearn": sklearn.__version__, "imblearn": imblearn.__version__, "cpu": os.cpu_count()}})

    def chia(self, k, seed):
        return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(self.Xtr, self.ytr))

    def tap(self, ten, idx):
        """(X, y) huấn luyện đã mã hóa + cân bằng cho các dòng `idx`, và bộ mã hóa; lưu tạm để chạy tiếp."""
        X, y = self.Xtr.iloc[idx].reset_index(drop=True), self.ytr[idx]
        bo = tao_bo_ma_hoa().fit(X)  # chỉ fit trên phần huấn luyện gốc
        path = self.cache / f"{ten}.npz"
        if path.exists():
            z = np.load(path)
            return z["X"], z["y"], bo
        t0 = time.time()
        Xr, yr = can_bang(self.kt, X, y, bo, self.epochs)
        print(f"   [{ten}] {len(y):,} → {len(yr):,} dòng, lớp 1 = {yr.mean():.1%}, {time.time() - t0:.0f}s", flush=True)
        ghi_npz(path, X=Xr, y=yr)
        return Xr, yr, bo

    def folds_do(self):
        for k, (tr, va) in enumerate(self.fold_do):
            X, y, bo = self.tap(f"do_{k}", tr)
            yield X, y, ma_hoa(bo, self.Xtr.iloc[va]), self.ytr[va]

    def chay_mo_hinh_con(self, ten):
        if (self.dir / f"{ten}.json").exists():
            print(f"   {MO_HINH[ten]}: đã có kết quả, bỏ qua")
            return
        t0 = time.time()
        path_ts = self.dir / f"{ten}_tham_so.json"
        if not path_ts.exists():
            tot, bang = do_tham_so(ten, self.cost, self.folds_do, self.n_jobs)
            ghi_json(path_ts, {"tot_nhat": tot, "bang_do": bang})
        ts = doc_json(path_ts)["tot_nhat"]
        print(f"   {MO_HINH[ten]}: tham số tốt nhất {ts}", flush=True)
        oof = np.zeros(len(self.ytr))
        for k, (tr, va) in enumerate(self.fold_cv):
            X, y, bo = self.tap(f"cv_{k}", tr)
            oof[va] = xac_suat(huan_luyen(ten, ts, self.cost, X, y, self.n_jobs), ma_hoa(bo, self.Xtr.iloc[va]))
        X, y, bo = self.tap("toan_bo", np.arange(len(self.ytr)))
        model = huan_luyen(ten, ts, self.cost, X, y, self.n_jobs)
        p = {t: xac_suat(model, ma_hoa(bo, self.data[t][0])) for t in ("val", "test")}
        self.luu(ten, ts, oof, p, time.time() - t0)

    def chay_stacking(self):
        if (self.dir / "stacking.json").exists():
            print("   Stacking: đã có kết quả, bỏ qua")
            return
        t0 = time.time()
        z = {m: np.load(self.dir / f"{m}.npz") for m in MO_HINH_CON}
        P = {t: np.column_stack([z[m][t] for m in MO_HINH_CON]) for t in ("oof", "val", "test")}
        C, bang, oof = do_meta(P["oof"], self.ytr, self.fold_id, self.cost)
        meta = tao_meta(C, self.cost).fit(P["oof"], self.ytr)
        ts = {"C": C, "he_so": dict(zip(MO_HINH_CON, meta.coef_[0].tolist()))}
        ghi_json(self.dir / "stacking_tham_so.json", {"tot_nhat": ts, "bang_do": bang})
        self.luu("stacking", ts, oof, {t: xac_suat(meta, P[t]) for t in ("val", "test")}, time.time() - t0)

    def luu(self, ten, ts, oof, p, giay):
        cv = [{"fold": k, **do_xep_hang(self.ytr[self.fold_id == k], oof[self.fold_id == k]),
               **do_tai_nguong(self.ytr[self.fold_id == k], oof[self.fold_id == k], 0.5)} for k in range(CV_FOLDS)]
        yv, yt = self.data["val"][1], self.data["test"][1]
        ng = nguong_toi_uu(yv, p["val"])
        kq = {t: {**do_xep_hang(y, p[t]), "nguong_0.5": do_tai_nguong(y, p[t], 0.5),
                  "nguong_val": do_tai_nguong(y, p[t], ng)} for t, y in [("val", yv), ("test", yt)]}
        ghi_npz(self.dir / f"{ten}.npz", oof=oof, val=p["val"], test=p["test"])
        ghi_json(self.dir / f"{ten}.json", {
            "ky_thuat": self.kt, "mo_hinh": ten, "na": (self.kt, ten) in NA, "tham_so": ts, "thoi_gian_s": giay,
            "cv": cv, "val": kq["val"], "test": kq["test"]})
        print(f"   ✔ {MO_HINH[ten]}: PR-AUC CV={np.mean([c['PR_AUC'] for c in cv]):.4f} "
              f"val={kq['val']['PR_AUC']:.4f} test={kq['test']['PR_AUC']:.4f} ({giay / 60:.1f} phút)", flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Chạy một kỹ thuật cân bằng với 5 mô hình.")
    ap.add_argument("--ky-thuat", required=True, choices=list(KY_THUAT))
    ap.add_argument("--n-jobs", type=int, default=-1, help="số luồng CPU, -1 = tất cả")
    ap.add_argument("--sample", type=int, default=None, help="chỉ dùng N dòng train để chạy thử")
    ap.add_argument("--ctgan-epochs", type=int, default=CTGAN_EPOCHS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = ap.parse_args()
    if a.sample and a.out_dir.resolve() == OUT_DIR.resolve():
        ap.error("chạy thử với --sample phải kèm --out-dir khác thư mục kết quả chính")
    t0 = time.time()
    print(f"=== {KY_THUAT[a.ky_thuat]} ===", flush=True)
    tn = ThiNghiem(a.ky_thuat, a.sample, a.out_dir, a.n_jobs, a.ctgan_epochs)
    for ten in MO_HINH_CON:
        tn.chay_mo_hinh_con(ten)
    tn.chay_stacking()
    shutil.rmtree(tn.cache)  # chỉ xóa các tập lấy mẫu tạm khi đã xong cả 5 mô hình
    print(f"✅ Xong {KY_THUAT[a.ky_thuat]} sau {(time.time() - t0) / 60:.1f} phút. Kết quả: {tn.dir}")


if __name__ == "__main__":
    main()

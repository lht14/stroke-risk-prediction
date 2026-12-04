"""Đo thời gian 1 epoch TabNet / MLP của bài 1 trên file cv_0 của một kỹ thuật, để biết trước thời gian chạy thật.

    python src/do_thoi_gian.py --technique ctgan_smotenc_focal --model tabnet
    python src/do_thoi_gian.py --technique focal_loss --model mlp
"""
import argparse
import sys
import time
from pathlib import Path

from cau_hinh import BALANCED_DIR, FEATURES, SINH_MAU, TARGET
from dac_trung import ma_hoa, nap_train, tao_bo_ma_hoa
from kho_can_bang import Kho, vi_tri_huan_luyen
from mo_hinh import danh_sach_cau_hinh
from mo_hinh_torch import tao_mo_hinh_torch
from tien_ich import thiet_bi


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Đo thời gian 1 epoch TabNet/MLP (cấu hình bài 1, Focal Loss).")
    ap.add_argument("--technique", default="ctgan_smotenc_focal")
    ap.add_argument("--model", choices=["tabnet", "mlp"], default="tabnet")
    ap.add_argument("--feature-set", choices=["raw", "enriched"], default="enriched")
    ap.add_argument("--balanced-dir", type=Path, default=BALANCED_DIR)
    a = ap.parse_args()
    kho = Kho(a.balanced_dir)
    X_all, y_all = nap_train()
    rid = kho.folds["row_id"].to_numpy()
    vt = vi_tri_huan_luyen(kho.folds, "cv_0")
    X_goc = X_all.iloc[rid[vt]].reset_index(drop=True)
    bo = tao_bo_ma_hoa(a.feature_set).fit(X_goc)
    if a.technique in SINH_MAU:
        kho.kiem_tra_ky_thuat(a.technique)
        df = kho.doc(a.technique, "cv_0", a.feature_set)
        X, y = ma_hoa(bo, df[FEATURES]), df[TARGET].to_numpy(dtype=int)
    else:
        X, y = ma_hoa(bo, X_goc), y_all[rid[vt]]
    ts = {**danh_sach_cau_hinh(a.model, "focal")[0], "n_epochs": 1}
    print(f"Thiết bị: {thiet_bi()} | {a.technique}/cv_0: {len(y):,} dòng, {X.shape[1]} cột | {ts}", flush=True)
    t0 = time.time()
    tao_mo_hinh_torch(a.model, ts, "focal").fit(X, y)
    print(f"1 epoch {a.model}: {time.time() - t0:.0f} giây")


if __name__ == "__main__":
    main()

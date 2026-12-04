"""GIAI ĐOẠN 1: xuất dữ liệu đã cân bằng một lần để cả nhóm dùng chung.

Chạy từ thư mục gốc repo (máy có GPU hoặc Colab cho ctgan, gan, ctgan_smotenc_focal):
    python src/export_balanced.py --technique smote_nc --out-dir data/balanced
    python src/export_balanced.py --technique all
    python src/export_balanced.py --technique smote_nc --sample 4000 --out-dir data/balanced_smoke   # chạy thử
    python src/export_balanced.py --validate-only --out-dir data/balanced

Ghi ra:
    <out-dir>/folds.csv                    row_id, tune_fold (seed 43), cv_fold (seed 42)
    <out-dir>/manifest.json                hash train_clean.csv và folds.csv, sample, seed
    <out-dir>/<technique>/{tune_0..2, cv_0..4, full}.csv.gz + manifest.json
    <out-dir>/validation_report.txt
    results/balancing_v2/gan_quality/<technique>.csv   (gan, ctgan, ctgan_smotenc_focal)
Bị ngắt thì chạy lại đúng lệnh: phần nào đã có trong manifest và khớp sha256 thì bỏ qua.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from can_bang import TUY_CHON_MAC_DINH, can_bang_tho
from cau_hinh import (BAI_BAO, BALANCED_DIR, CO_TOMEK, CTGAN_HE_SO_BAI_1, FOLD_PARTS, GAN_X3, OUT_DIR_V2, RATIO, SEED, SINH_MAU, TARGET,
                      TRAIN_PATH, TUNE_SEED)
from dac_trung import chon_mau, nap_train
from gan import chat_luong_mau
from kho_can_bang import (COT_GIU, duong_dan_phan, kiem_tra_thu_muc, tao_folds, vi_tri_huan_luyen)
from tien_ich import (doc_json, ghi_json, git_commit, phien_ban_thu_vien, sha256_file, sha256_van_ban, thiet_bi)

# nguồn của từng tham số sinh mẫu: "bài báo" | "mặc định thư viện" | "lệch có chủ đích" | "GIẢ ĐỊNH"
NGUON = {
    "smote_nc": {"k_neighbors = 5": "mặc định thư viện (imblearn)", "RATIO 1:1": "mặc định thư viện ('auto')",
                 "general_health coi là danh nghĩa": "lệch có chủ đích"},
    "kmeans_smote": {"k_neighbors = 2, 8 cụm MiniBatchKMeans, 1:1": "mặc định thư viện (imblearn)",
                     "cluster_balance_threshold = tỉ lệ đột quỵ của phần huấn luyện":
                         "lệch có chủ đích ('auto' ≈ 0,45: không cụm nào đạt với 5,4% đột quỵ)",
                     "sinh trên 17 thuộc tính raw rồi giải mã": "lệch có chủ đích"},
    "rose_tomek": {"N = n_train, p = 0.5, hmult = 1": "mặc định thư viện (ROSE::ROSE trong R)",
                   "Tomek chỉ xóa lớp 0": "bài báo (ubTomek)", "lam_tron biến số": "lệch có chủ đích"},
    "rose_tomek_oversample": {"ROSE bản v1 chỉ oversample lớp 1": "lệch có chủ đích (giữ để so với v1)"},
    "ctgan": {"epochs = 300, batch_size = 500": "mặc định thư viện (ctgan)",
              "fit chỉ trên lớp 1 của phần huấn luyện": "lệch có chủ đích (thí nghiệm thành phần)"},
    "ctgan_smotenc_focal": {"thứ tự CTGAN (cả hai lớp) → SMOTE-NC 1:1 → Focal": "bài báo",
                            "CTGAN epochs = 300, batch_size = 500": "mặc định thư viện (ctgan)",
                            "SMOTE-NC k = 5": "mặc định thư viện (imblearn)",
                            "CTGAN sinh 1 × n_train (bài ≈ ×13,7)": "lệch có chủ đích (không khả thi)",
                            "CTGAN fit sau khi chia fold": "lệch có chủ đích (tránh rò rỉ)"},
    "gan": {"kiến trúc, epochs, lr, batch": "GIẢ ĐỊNH (bài không công bố, GAN tự viết)", "1:1": "quy trình nhóm"},
    "gan_x3": {"kiến trúc, epochs, lr, batch": "GIẢ ĐỊNH (bài không công bố, GAN tự viết)",
               "n1 sau tăng cường = 3 × n1 (TD-AUG)": "bài báo", "cùng generator với gan": "quy trình nhóm"},
}
KIEM_CHAT_LUONG = ("gan", "gan_x3", "ctgan")


def ghi_csv_gz(df, path):
    """Ghi gzip với mtime = 0 để cùng dữ liệu cho cùng sha256; ghi tạm rồi đổi tên."""
    tam = path.with_name(path.name + ".tmp")
    df.to_csv(tam, index=False, compression={"method": "gzip", "mtime": 0})
    tam.replace(path)


def chuan_bi_goc(out, sample):
    """Tạo (hoặc kiểm tra lại) folds.csv và manifest.json chung; trả về (X, y toàn bộ train, folds, manifest)."""
    out.mkdir(parents=True, exist_ok=True)
    X, y = nap_train()
    rid = chon_mau(y, sample)
    folds = tao_folds(y[rid], rid)
    path_f, path_m = out / "folds.csv", out / "manifest.json"
    if path_f.exists():
        cu = pd.read_csv(path_f)
        if not cu.equals(folds):
            sys.exit(f"{path_f} đã có nhưng khác cách chia hiện tại (sample={sample}). Dùng --out-dir khác.")
    else:
        tam = path_f.with_name("folds.csv.tmp")
        folds.to_csv(tam, index=False, lineterminator="\n")
        tam.replace(path_f)
    commit, ban = git_commit()
    mf = {"train_clean": str(TRAIN_PATH.name), "train_clean_sha256": sha256_van_ban(TRAIN_PATH),
          "folds_sha256": sha256_file(path_f), "n_rows": len(folds),
          "class_counts": {str(k): int(v) for k, v in pd.Series(y[rid]).value_counts().sort_index().items()},
          "sample": sample, "seed_cv": SEED, "seed_tune": TUNE_SEED, "ratio": RATIO,
          "git_commit": commit, "git_dirty": ban}
    if path_m.exists():
        cu = doc_json(path_m)
        for k in ("train_clean_sha256", "folds_sha256", "sample"):
            if cu[k] != mf[k]:
                sys.exit(f"{path_m}: {k} khác lần xuất trước ({cu[k]} ≠ {mf[k]}). Dùng --out-dir khác.")
        mf = cu
    else:
        ghi_json(path_m, mf)
    return X, y, folds, mf


def xuat_ky_thuat(kt, out, X, y, folds, mf_goc, tc, sample):
    d = out / kt
    d.mkdir(exist_ok=True)
    path_m = d / "manifest.json"
    commit, ban = git_commit()
    tham_so = {"ratio": RATIO, "seed": SEED}
    if kt in ("ctgan", "ctgan_smotenc_focal"):
        tham_so.update(ctgan_epochs=tc["ctgan_epochs"], ctgan_batch_size=500)
    if kt == "ctgan_smotenc_focal":
        tham_so["ctgan_he_so_sinh"] = CTGAN_HE_SO_BAI_1
    if kt in ("gan", "gan_x3"):
        tham_so.update(gan=tc["gan"], gan_mult=GAN_X3 if kt == "gan_x3" else None)
    if kt == "rose_tomek":
        tham_so.update(N="n_train", p=tc["rose_p"], hmult=tc["rose_hmult"])
    if kt in CO_TOMEK:
        tham_so["tomek"] = "TomekLinks(sampling_strategy=[0]) trên không gian raw và enriched"
    mf = doc_json(path_m) if path_m.exists() else {"files": {}}
    if mf.get("params", tham_so) != tham_so or mf.get("folds_sha256", mf_goc["folds_sha256"]) != mf_goc["folds_sha256"]:
        sys.exit(f"{path_m} được xuất với tham số/folds khác. Xóa thư mục {d} hoặc dùng --out-dir khác.")
    mf.update({"technique": kt, "paper": BAI_BAO.get(kt), "params": tham_so, "sources": NGUON.get(kt, {}),
               "seed": SEED, "sample": sample, "git_commit": commit, "git_dirty": ban,
               "train_clean_sha256": mf_goc["train_clean_sha256"], "folds_sha256": mf_goc["folds_sha256"],
               "device": thiet_bi(), "libraries": phien_ban_thu_vien()})
    rid_all = folds["row_id"].to_numpy()
    for phan in FOLD_PARTS:
        path = duong_dan_phan(out, kt, phan)
        if phan in mf["files"] and path.exists() and sha256_file(path) == mf["files"][phan]["sha256"]:
            print(f"   [{kt}/{phan}] đã có, bỏ qua", flush=True)
            continue
        vt = vi_tri_huan_luyen(folds, phan)
        rid = rid_all[vt]
        t0 = time.time()
        tc_phan = {**tc, "gan_cache": out / "_gan_models" / f"{phan}.pt"} if kt in ("gan", "gan_x3") else dict(tc)
        tc_phan["thong_ke"] = {}
        df = can_bang_tho(kt, X.iloc[rid], y[rid], rid, tc_phan)
        ghi_csv_gz(df, path)
        ghi = {"rows": len(df), "class_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
               "n_synthetic": int(df["is_synthetic"].sum()), "n_train_part": len(rid),
               "seconds": round(time.time() - t0, 1), "sha256": sha256_file(path)}
        if tc_phan["thong_ke"]:
            ghi["clusters"] = tc_phan["thong_ke"]
            if ghi["clusters"]["so_cum_chon"] <= 2:
                ghi["canh_bao"] = f"chỉ {ghi['clusters']['so_cum_chon']} cụm được chọn để sinh mẫu"
                print(f"   ⚠️ [{kt}/{phan}] {ghi['canh_bao']}", flush=True)
        if kt in ("gan", "gan_x3"):
            ghi["generator_sha256"] = sha256_file(tc_phan["gan_cache"])
        for c in COT_GIU:
            if c in df.columns:
                ghi[c] = {str(k): int(v) for k, v in df.loc[df[c] == 1, TARGET].value_counts().sort_index().items()}
        mf["files"][phan] = ghi
        mf["total_seconds"] = round(sum(f["seconds"] for f in mf["files"].values()), 1)
        ghi_json(path_m, mf)
        cum = f", cụm chọn {ghi['clusters']['so_cum_chon']}/{ghi['clusters']['so_cum']}" if "clusters" in ghi else ""
        print(f"   [{kt}/{phan}] {len(rid):,} → {len(df):,} dòng, lớp {ghi['class_counts']}, "
              f"{ghi['n_synthetic']:,} tổng hợp{cum}, {ghi['seconds']:.0f}s", flush=True)
        if phan == "full" and kt in KIEM_CHAT_LUONG:
            q = out / "_gan_quality" if sample else OUT_DIR_V2 / "gan_quality"
            q.mkdir(parents=True, exist_ok=True)
            that = X.iloc[rid][y[rid] == 1]
            gia = df[(df["is_synthetic"] == 1) & (df[TARGET] == 1)]
            bang = chat_luong_mau(that, gia)
            bang.to_csv(q / f"{kt}.csv", index=False, encoding="utf-8-sig")
            tom = bang.groupby("thuoc_tinh").agg(ks_stat=("ks_stat", "first"), tvd=("tvd", "first"))
            print(f"   chất lượng mẫu sinh → {q / (kt + '.csv')}\n{tom.round(3).to_string()}", flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Giai đoạn 1: xuất dữ liệu đã cân bằng.")
    ap.add_argument("--technique", nargs="+", default=[], help=f"một hoặc nhiều trong {SINH_MAU}, hoặc all")
    ap.add_argument("--out-dir", type=Path, default=BALANCED_DIR)
    ap.add_argument("--sample", type=int, default=None, help="chỉ dùng N dòng train để chạy thử")
    # chỉ để chạy thử nhanh (kèm --sample); bản chính dùng mặc định
    ap.add_argument("--ctgan-epochs", type=int, default=TUY_CHON_MAC_DINH["ctgan_epochs"], help=argparse.SUPPRESS)
    ap.add_argument("--gan-epochs", type=int, default=TUY_CHON_MAC_DINH["gan"]["epochs"], help=argparse.SUPPRESS)
    ap.add_argument("--validate-only", action="store_true")
    a = ap.parse_args()
    kts = SINH_MAU if a.technique == ["all"] else a.technique
    la = set(kts) - set(SINH_MAU)
    if la:
        ap.error(f"kỹ thuật không sinh mẫu hoặc không có: {sorted(la)}. no_balancing, cost_sensitive, focal_loss "
                 "không cần xuất (chỉ cần folds.csv: chạy lệnh này với --technique bất kỳ hoặc --validate-only).")
    if a.sample and a.out_dir.resolve() == BALANCED_DIR.resolve():
        ap.error("chạy thử với --sample phải kèm --out-dir khác data/balanced")
    if not a.sample and (a.ctgan_epochs != TUY_CHON_MAC_DINH["ctgan_epochs"]
                         or a.gan_epochs != TUY_CHON_MAC_DINH["gan"]["epochs"]):
        ap.error("--ctgan-epochs / --gan-epochs chỉ dùng khi chạy thử với --sample")
    t0 = time.time()
    X, y, folds, mf = chuan_bi_goc(a.out_dir, a.sample)
    print(f"folds.csv: {len(folds):,} dòng, sha256 {mf['folds_sha256'][:12]}…", flush=True)
    if not a.validate_only:
        tc = {**TUY_CHON_MAC_DINH, "ctgan_epochs": a.ctgan_epochs,
              "gan": {**TUY_CHON_MAC_DINH["gan"], "epochs": a.gan_epochs}}
        for kt in kts:
            print(f"=== {kt} ===", flush=True)
            xuat_ky_thuat(kt, a.out_dir, X, y, folds, mf, tc, a.sample)
    bao_cao, so_loi = kiem_tra_thu_muc(a.out_dir)
    (a.out_dir / "validation_report.txt").write_text(bao_cao + "\n", encoding="utf-8")
    print(bao_cao)
    print(f"{'✅' if not so_loi else '❌'} Xong sau {(time.time() - t0) / 60:.1f} phút. Báo cáo: "
          f"{a.out_dir / 'validation_report.txt'}")
    sys.exit(1 if so_loi else 0)


if __name__ == "__main__":
    main()

"""GIAI ĐOẠN 2: chạy MỘT kỹ thuật cân bằng với một nhóm mô hình, đọc dữ liệu đã cân bằng từ giai đoạn 1.

Chạy từ thư mục gốc repo (đúng tag v2-freeze):
    python src/chay.py --technique smote_nc --feature-set raw --balanced-dir data/balanced
    python src/chay.py --technique smote_nc --feature-set enriched
    python src/chay.py --technique rose_tomek --paper-models            # nhóm mô hình theo bài báo (enriched)
    python src/chay.py --technique no_balancing --feature-set raw        # chỉ cần data/balanced/folds.csv
    python src/chay.py --technique smote_nc --balanced-dir data/balanced_smoke --out-dir results/smoke_test

Kỹ thuật: no_balancing, cost_sensitive, rose_tomek, rose_tomek_oversample, kmeans_smote, ctgan, smote_nc, gan,
focal_loss, ctgan_smotenc_focal (bí danh cũ: --ky-thuat, khong_can_bang).
Bị ngắt thì chạy lại đúng lệnh cũ: mô hình và tập đã mã hóa xong được dùng lại.

Quy trình cho mỗi (kỹ thuật, bộ đặc trưng):
    0. Kiểm tra hash train_clean.csv, folds.csv và sha256 từng file của kỹ thuật với manifest.
    1. Dò tham số từng mô hình bằng 3-fold (folds.csv, tune_fold), theo PR-AUC. Phần huấn luyện lấy từ file
       đã cân bằng; fold kiểm định luôn lấy từ train_clean.csv gốc.
    2. 5-fold CV (cv_fold) với tham số tốt nhất; xác suất out-of-fold dùng cho Stacking.
    3. Huấn luyện trên toàn bộ train (file full); chọn ngưỡng (F2) trên val; báo cáo val và test.
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from cau_hinh import (BALANCED_DIR, BI_DANH, CHI_BAI_BAO, CO_TOMEK, COST_SENSITIVE, CV_FOLDS, FEATURES, FOCAL, KY_THUAT,
                      MLP_MA_TRAN, MO_HINH, MO_HINH_BAI_BAO, MO_HINH_CHUNG, MO_HINH_CON, NA, OUT_DIR_V2, RATIO, SEED,
                      SINH_MAU, TARGET, TUNE_FOLDS)
from danh_gia import do_tai_nguong, do_xep_hang, nguong_toi_uu
from dac_trung import ma_hoa, nap_du_lieu, nap_train, tao_bo_ma_hoa
from kho_can_bang import Kho, LoiKho, vi_tri_huan_luyen
from mo_hinh import danh_sach_cau_hinh, do_meta, do_tham_so, huan_luyen, tao_meta, xac_suat
from tien_ich import (doc_json, ghi_json, ghi_npz, git_commit, phien_ban_thu_vien, sha256_file, thiet_bi)


def che_do_cua(ky_thuat):
    return "cost" if ky_thuat in COST_SENSITIVE else "focal" if ky_thuat in FOCAL else None


class ThiNghiem:
    def __init__(self, ky_thuat, feature_set, nhom, kho, out_dir, n_jobs, inline=False):
        self.kt, self.fs, self.nhom, self.kho, self.n_jobs, self.inline = ky_thuat, feature_set, nhom, kho, n_jobs, inline
        self.che_do = che_do_cua(ky_thuat)
        self.dir = out_dir / ("paper_models" if nhom == "bai_bao" else feature_set) / ky_thuat
        self.cache = self.dir / "_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.mf_kt = kho.kiem_tra_ky_thuat(ky_thuat) if ky_thuat in SINH_MAU else None
        self.kiem_tra_cau_hinh()
        X_all, y_all = nap_train()
        self.rid = kho.folds["row_id"].to_numpy()
        self.Xtr, self.ytr = X_all.iloc[self.rid].reset_index(drop=True), y_all[self.rid]
        du_lieu = nap_du_lieu()
        self.data = {t: du_lieu[t] for t in ("val", "test")}
        self.fold_id = kho.folds["cv_fold"].to_numpy()
        self.tune_id = kho.folds["tune_fold"].to_numpy()

    def kiem_tra_cau_hinh(self):
        """Không cho trộn kết quả của hai cấu hình khác nhau trong cùng thư mục."""
        commit, ban = git_commit()
        path_mf = self.kho.goc / self.kt / "manifest.json"
        ch = {"technique": self.kt, "feature_set": self.fs, "model_group": self.nhom, "sample": self.kho.sample,
              "seed": SEED, "ratio": RATIO, "cv": CV_FOLDS, "tune_folds": TUNE_FOLDS,
              "folds_sha256": self.kho.manifest["folds_sha256"],
              "train_clean_sha256": self.kho.manifest["train_clean_sha256"],
              "balanced_manifest": str(path_mf) if self.mf_kt else None,
              "balanced_manifest_sha256": sha256_file(path_mf) if self.mf_kt else None,
              "inline": self.inline, "git_commit": commit}
        path = self.dir / "run_config.json"
        if path.exists():
            cu = doc_json(path)["config"]
            khac = {k: (cu.get(k), v) for k, v in ch.items() if k != "balanced_manifest" and cu.get(k) != v}
            if khac:
                sys.exit(f"{path} thuộc cấu hình khác: {khac}. Dùng --out-dir khác hoặc xóa {self.dir} rồi chạy lại.")
        cu_dung_lai = doc_json(path).get("reused_from", {}) if path.exists() else {}
        rc = {"config": ch, "git_dirty": ban, "device": thiet_bi(), "libraries": phien_ban_thu_vien()}
        if cu_dung_lai:
            rc["reused_from"] = cu_dung_lai
        ghi_json(path, rc)
        self.ch = ch

    def thu_dung_lai(self, ten):
        """paper_models MLP của focal_loss / ctgan_smotenc_focal = MLP của ma trận (enriched): cùng dữ liệu, cùng
        cấu hình bài 1. Dùng lại nếu cấu hình chạy, hash dữ liệu và tham số khớp; không thì trả về lý do (huấn luyện)."""
        if not (self.nhom == "bai_bao" and ten == "mlp" and self.kt in FOCAL and self.kt in MLP_MA_TRAN):
            return "không thuộc trường hợp dùng lại"
        nguon = self.dir.parent.parent / "enriched" / self.kt
        file = [nguon / f for f in ("run_config.json", "mlp.json", "mlp.npz", "mlp_params.json")]
        if not all(f.exists() for f in file):
            return f"chưa có kết quả MLP của ma trận ở {nguon} (chạy --feature-set enriched trước)"
        cu = doc_json(file[0])["config"]
        bo_qua = ("model_group", "balanced_manifest")
        khac = [k for k, v in self.ch.items() if k not in bo_qua and cu.get(k) != v]
        if khac:
            return f"cấu hình / hash dữ liệu khác: {khac}"
        kq = doc_json(file[1])
        if kq.get("che_do") != self.che_do or kq.get("na"):
            return "chế độ hàm mất mát khác"
        cau_hinh_nay = danh_sach_cau_hinh("mlp", self.che_do)
        ts_nguon = {k: v for k, v in doc_json(file[3])["tot_nhat"].items() if k != "n_epochs"}
        if len(cau_hinh_nay) != 1 or cau_hinh_nay[0] != ts_nguon:
            return "tham số MLP khác"
        shutil.copyfile(file[2], self.dir / "mlp.npz")
        shutil.copyfile(file[3], self.dir / "mlp_params.json")
        h = {"dir": str(nguon), "mlp.npz_sha256": sha256_file(file[2]), "mlp_params.json_sha256": sha256_file(file[3])}
        ghi_json(self.dir / "mlp.json", {**kq, "model_group": self.nhom, "reused_from": h})
        path = self.dir / "run_config.json"
        rc = doc_json(path)
        rc.setdefault("reused_from", {})["mlp"] = h
        ghi_json(path, rc)
        print(f"   MLP: dùng lại kết quả của ma trận ({nguon}), không huấn luyện lại", flush=True)
        return None

    def tap(self, phan):
        """(X, y) huấn luyện đã mã hóa cho `phan` (tune_k / cv_k / full), và bộ mã hóa; lưu tạm để chạy tiếp."""
        vt = vi_tri_huan_luyen(self.kho.folds, phan)
        X_goc, y_goc = self.Xtr.iloc[vt].reset_index(drop=True), self.ytr[vt]
        bo = tao_bo_ma_hoa(self.fs).fit(X_goc)  # chỉ fit trên phần huấn luyện gốc (chưa lấy mẫu lại)
        path = self.cache / f"{phan}.npz"
        if path.exists():
            z = np.load(path)
            return z["X"], z["y"], bo
        if self.kt not in SINH_MAU:
            Xr, yr = ma_hoa(bo, X_goc), y_goc
        else:
            if self.inline:  # chỉ để kiểm thử: sinh trực tiếp như v1, cùng tham số với manifest
                from can_bang import can_bang_tho, chon_cot_giu
                tc = _tuy_chon_tu_manifest(self.mf_kt)
                df = chon_cot_giu(can_bang_tho(self.kt, X_goc, y_goc, self.rid[vt], tc), self.kt, self.fs)
            else:
                df = self.kho.doc(self.kt, phan, self.fs)
            Xr, yr = ma_hoa(bo, df[FEATURES]), df[TARGET].to_numpy(dtype=int)
        Xr, yr = np.ascontiguousarray(Xr, dtype=np.float32), np.asarray(yr, dtype=int)
        print(f"   [{phan}] {len(y_goc):,} → {len(yr):,} dòng, lớp 1 = {yr.mean():.1%}, {Xr.shape[1]} cột", flush=True)
        ghi_npz(path, X=Xr, y=yr)
        return Xr, yr, bo

    def kiem_dinh(self, bo, mask):
        return ma_hoa(bo, self.Xtr[mask]), self.ytr[mask]

    def folds_do(self):
        for k in range(TUNE_FOLDS):
            X, y, bo = self.tap(f"tune_{k}")
            Xv, yv = self.kiem_dinh(bo, self.tune_id == k)
            yield X, y, Xv, yv

    def ghi_na(self, ten):
        ghi_json(self.dir / f"{ten}.json", {"ky_thuat": self.kt, "mo_hinh": ten, "feature_set": self.fs,
                                            "model_group": self.nhom, "na": True})
        print(f"   {MO_HINH[ten]}: N/A với {self.kt}")

    def chay_mo_hinh(self, ten):
        if (self.dir / f"{ten}.json").exists():
            print(f"   {MO_HINH[ten]}: đã có kết quả, bỏ qua")
            return
        ly_do = self.thu_dung_lai(ten)
        if ly_do is None:
            return
        if ten == "mlp" and self.nhom == "bai_bao" and self.kt in FOCAL:
            print(f"   MLP: không dùng lại được ({ly_do}), huấn luyện bình thường", flush=True)
        t0 = time.time()
        path_ts = self.dir / f"{ten}_params.json"
        if not path_ts.exists():
            bai_1 = ten == "mlp" and self.nhom == "chung" and self.kt in MLP_MA_TRAN
            tot, bang = do_tham_so(ten, self.che_do, self.folds_do, self.n_jobs, bai_1)
            ghi_json(path_ts, {"tot_nhat": tot, "bang_do": bang})
        ts = doc_json(path_ts)["tot_nhat"]
        print(f"   {MO_HINH[ten]}: tham số tốt nhất {ts}", flush=True)
        oof = np.zeros(len(self.ytr))
        for k in range(CV_FOLDS):
            X, y, bo = self.tap(f"cv_{k}")
            Xv, _ = self.kiem_dinh(bo, self.fold_id == k)
            oof[self.fold_id == k] = xac_suat(huan_luyen(ten, ts, self.che_do, X, y, self.n_jobs), Xv)
        X, y, bo = self.tap("full")
        model = huan_luyen(ten, ts, self.che_do, X, y, self.n_jobs)
        p = {t: xac_suat(model, ma_hoa(bo, self.data[t][0])) for t in ("val", "test")}
        self.luu(ten, ts, oof, p, time.time() - t0)

    def chay_stacking(self):
        if (self.dir / "stacking.json").exists():
            print("   Stacking: đã có kết quả, bỏ qua")
            return
        t0 = time.time()
        z = {m: np.load(self.dir / f"{m}.npz") for m in MO_HINH_CON}
        P = {t: np.column_stack([z[m][t] for m in MO_HINH_CON]) for t in ("oof", "val", "test")}
        C, bang, oof = do_meta(P["oof"], self.ytr, self.fold_id, self.che_do)
        meta = tao_meta(C, self.che_do).fit(P["oof"], self.ytr)
        ts = {"C": C, "he_so": dict(zip(MO_HINH_CON, meta.coef_[0].tolist()))}
        ghi_json(self.dir / "stacking_params.json", {"tot_nhat": ts, "bang_do": bang})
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
            "ky_thuat": self.kt, "mo_hinh": ten, "feature_set": self.fs, "model_group": self.nhom,
            "che_do": self.che_do, "na": (self.kt, ten) in NA, "tham_so": ts, "thoi_gian_s": giay,
            "cv": cv, "val": kq["val"], "test": kq["test"]})
        print(f"   ✔ {MO_HINH[ten]}: PR-AUC CV={np.mean([c['PR_AUC'] for c in cv]):.4f} "
              f"val={kq['val']['PR_AUC']:.4f} test={kq['test']['PR_AUC']:.4f} ({giay / 60:.1f} phút)", flush=True)


def _tuy_chon_tu_manifest(mf):
    """Tham số sinh mẫu ghi trong manifest → tuy_chon của can_bang_tho (để chế độ inline sinh giống hệt)."""
    from can_bang import TUY_CHON_MAC_DINH
    ps = mf["params"]
    tc = dict(TUY_CHON_MAC_DINH)
    if "ctgan_epochs" in ps:
        tc["ctgan_epochs"] = ps["ctgan_epochs"]
    if "gan" in ps:
        tc["gan"] = ps["gan"]
    if "hmult" in ps:
        tc.update(rose_p=ps["p"], rose_hmult=ps["hmult"])
    return tc


def danh_sach_mo_hinh(kt, nhom, chon):
    if nhom == "bai_bao":
        ds = MO_HINH_BAI_BAO[kt]
    else:
        ds = list(MO_HINH_CHUNG) + (["mlp"] if kt in MLP_MA_TRAN else [])  # MLP của ma trận (focal + baseline BCE)
    if chon:
        la = set(chon) - set(ds)
        if la:
            raise SystemExit(f"--models {sorted(la)} không thuộc nhóm này; được chọn: {ds}")
        ds = [m for m in ds if m in chon]
    return ds


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Giai đoạn 2: chạy một kỹ thuật cân bằng với một nhóm mô hình.")
    ap.add_argument("--technique", "--ky-thuat", dest="technique", required=True,
                    choices=list(KY_THUAT) + list(BI_DANH))
    ap.add_argument("--feature-set", choices=["raw", "enriched"], default="enriched")
    ap.add_argument("--balanced-dir", type=Path, default=BALANCED_DIR)
    ap.add_argument("--paper-models", action="store_true", help="chạy nhóm mô hình theo bài báo (chỉ enriched)")
    ap.add_argument("--models", nargs="+", default=None, help="chỉ chạy các mô hình này (mặc định: cả nhóm)")
    ap.add_argument("--n-jobs", type=int, default=-1, help="số luồng CPU, -1 = tất cả")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR_V2)
    ap.add_argument("--inline", action="store_true", help=argparse.SUPPRESS)  # kiểm thử: sinh mẫu trực tiếp
    ap.add_argument("--keep-cache", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    kt = BI_DANH.get(a.technique, a.technique)
    nhom = "bai_bao" if a.paper_models else "chung"
    if kt in CHI_BAI_BAO and nhom != "bai_bao":
        ap.error(f"{kt} chỉ chạy trong nhóm mô hình theo bài báo: thêm --paper-models")
    if nhom == "bai_bao":
        if a.feature_set != "enriched":
            ap.error("--paper-models chỉ dùng bộ enriched")
        if kt not in MO_HINH_BAI_BAO:
            ap.error(f"{kt} không có nhóm mô hình theo bài báo")
    try:
        kho = Kho(a.balanced_dir)
    except LoiKho as e:
        sys.exit(f"❌ {e}")
    if kho.sample and a.out_dir.resolve() == OUT_DIR_V2.resolve():
        ap.error(f"{a.balanced_dir} là dữ liệu chạy thử (sample={kho.sample}); phải kèm --out-dir khác results/balancing_v2")
    ds = danh_sach_mo_hinh(kt, nhom, a.models)
    t0 = time.time()
    print(f"=== {KY_THUAT[kt]} | {a.feature_set} | nhóm {nhom} | {ds} ===", flush=True)
    try:
        tn = ThiNghiem(kt, a.feature_set, nhom, kho, a.out_dir, a.n_jobs, a.inline)
    except LoiKho as e:
        sys.exit(f"❌ {e}")
    if kt in CO_TOMEK:
        print(f"   Tomek: dùng cột keep_{a.feature_set}")
    can_stacking = "stacking" in ds
    con = [m for m in ds if m != "stacking"]
    if can_stacking:  # mô hình con của Stacking phải có kết quả, kể cả khi bảng ghi N/A (KNN của cost-sensitive)
        con = list(dict.fromkeys(con + MO_HINH_CON))
    for ten in con:
        can_cho_stacking = can_stacking and ten in MO_HINH_CON and (kt, "stacking") not in NA
        if (kt, ten) in NA and not can_cho_stacking:
            tn.ghi_na(ten)
        else:
            tn.chay_mo_hinh(ten)
    if can_stacking:
        if (kt, "stacking") in NA:
            tn.ghi_na("stacking")
        else:
            tn.chay_stacking()
    if not a.keep_cache:
        shutil.rmtree(tn.cache)  # chỉ xóa các tập tạm khi đã xong cả nhóm
    print(f"✅ Xong {KY_THUAT[kt]} sau {(time.time() - t0) / 60:.1f} phút. Kết quả: {tn.dir}")


if __name__ == "__main__":
    main()

"""Kho dữ liệu đã cân bằng (data/balanced/) dùng chung cho hai giai đoạn: folds.csv, file từng phần, manifest,
kiểm tra hash (giai đoạn 2) và kiểm tra toàn diện sau khi xuất (giai đoạn 1).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from cau_hinh import (CO_TOMEK, CV_FOLDS, FEATURES, FOLD_PARTS, SEED, SINH_MAU, TARGET, TRAIN_PATH, TUNE_FOLDS,
                      TUNE_SEED)
from dac_trung import kiem_tra_hop_le, nap_train
from tien_ich import doc_json, sha256_file, sha256_van_ban

COT_FILE = ["row_id", "is_synthetic"] + FEATURES + [TARGET]
COT_GIU = ["keep_raw", "keep_enriched"]
KHONG_GIU_THAT = {"rose_tomek"}  # ROSE theo R thay toàn bộ tập huấn luyện bằng mẫu tổng hợp
TONG_HOP_CO_LOP_0 = {"rose_tomek", "ctgan_smotenc_focal"}  # ROSE (R) và CTGAN cả hai lớp sinh cả lớp 0


class LoiKho(RuntimeError):
    """Dữ liệu đã cân bằng không khớp manifest / folds / train_clean."""


def tao_folds(y, row_id):
    """Chia fold MỘT LẦN, giữ đúng seed v1: dò tham số 3-fold seed 43, CV 5-fold seed 42."""
    tune = np.zeros(len(y), dtype=int)
    cv = np.zeros(len(y), dtype=int)
    for k, (_, va) in enumerate(StratifiedKFold(TUNE_FOLDS, shuffle=True, random_state=TUNE_SEED).split(row_id, y)):
        tune[va] = k
    for k, (_, va) in enumerate(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED).split(row_id, y)):
        cv[va] = k
    return pd.DataFrame({"row_id": np.asarray(row_id, dtype=int), "tune_fold": tune, "cv_fold": cv})


def vi_tri_huan_luyen(folds, phan):
    """Vị trí (theo thứ tự dòng trong folds.csv) của phần huấn luyện ứng với `phan`."""
    loai, _, k = phan.partition("_")
    if phan == "full":
        return np.arange(len(folds))
    cot = {"tune": "tune_fold", "cv": "cv_fold"}[loai]
    return np.flatnonzero(folds[cot].to_numpy() != int(k))


def duong_dan_phan(goc, ky_thuat, phan):
    return Path(goc) / ky_thuat / f"{phan}.csv.gz"


def doc_phan(goc, ky_thuat, phan):
    return pd.read_csv(duong_dan_phan(goc, ky_thuat, phan), keep_default_na=False)


class Kho:
    """Đọc data/balanced/ cho giai đoạn 2, kiểm tra hash trước khi dùng."""

    def __init__(self, goc):
        self.goc = Path(goc)
        path = self.goc / "manifest.json"
        if not path.exists():
            raise LoiKho(f"Không thấy {path}. Tải thư mục data/balanced/ từ Drive về đúng chỗ (xem docs/run_guide.md).")
        self.manifest = doc_json(path)
        self.folds = pd.read_csv(self.goc / "folds.csv")
        h = sha256_file(self.goc / "folds.csv")
        if h != self.manifest["folds_sha256"]:
            raise LoiKho(f"folds.csv có sha256 {h[:12]}… khác manifest ({self.manifest['folds_sha256'][:12]}…). "
                         "Tải lại folds.csv và manifest.json từ Drive.")
        h = sha256_van_ban(TRAIN_PATH)
        if h != self.manifest["train_clean_sha256"]:
            raise LoiKho(f"{TRAIN_PATH} có hash {h[:12]}… khác hash lúc xuất ({self.manifest['train_clean_sha256'][:12]}…). "
                         "Dữ liệu train của bạn không giống người xuất; cập nhật repo đúng tag v2-freeze.")
        self.sample = self.manifest.get("sample")
        self._mf = {}

    def manifest_ky_thuat(self, ky_thuat):
        if ky_thuat not in self._mf:
            path = self.goc / ky_thuat / "manifest.json"
            if not path.exists():
                raise LoiKho(f"Không thấy {path}. Tải thư mục data/balanced/{ky_thuat}/ từ Drive.")
            mf = doc_json(path)
            if mf["folds_sha256"] != self.manifest["folds_sha256"]:
                raise LoiKho(f"{path} được xuất với folds.csv khác folds.csv hiện tại.")
            self._mf[ky_thuat] = mf
        return self._mf[ky_thuat]

    def kiem_tra_ky_thuat(self, ky_thuat):
        """Kiểm tra sha256 của cả 9 file trước khi chạy; lệch thì dừng."""
        mf = self.manifest_ky_thuat(ky_thuat)
        for phan in FOLD_PARTS:
            path = duong_dan_phan(self.goc, ky_thuat, phan)
            if phan not in mf["files"] or not path.exists():
                raise LoiKho(f"Thiếu {path} (hoặc manifest chưa ghi). Tải đủ 9 file của {ky_thuat}.")
            h = sha256_file(path)
            if h != mf["files"][phan]["sha256"]:
                raise LoiKho(f"{path}: sha256 {h[:12]}… khác manifest ({mf['files'][phan]['sha256'][:12]}…). "
                             "File hỏng hoặc khác phiên bản; tải lại từ Drive.")
        return mf

    def doc(self, ky_thuat, phan, feature_set):
        from can_bang import chon_cot_giu
        return chon_cot_giu(doc_phan(self.goc, ky_thuat, phan), ky_thuat, feature_set)


# ------------------------------------------------------------------ kiểm tra sau khi xuất (giai đoạn 1)
def kiem_tra_file(df, ky_thuat, phan, folds, X_train, y_train, ghi):
    """Danh sách lỗi của một file. X_train/y_train: toàn bộ train_clean (chỉ số = row_id)."""
    loi = []
    cot = COT_FILE + (COT_GIU if ky_thuat in CO_TOMEK else [])
    if list(df.columns) != cot:
        return [f"cột {list(df.columns)} khác {cot}"]
    loi += kiem_tra_hop_le(df)
    if not df[TARGET].isin([0, 1]).all() or not df["is_synthetic"].isin([0, 1]).all():
        loi.append("stroke / is_synthetic có giá trị khác 0/1")
    if ((df["row_id"] == -1) != (df["is_synthetic"] == 1)).any():
        loi.append("is_synthetic không khớp row_id = -1")
    that = df[df["row_id"] >= 0]
    rid = that["row_id"].to_numpy()
    duoc_phep = folds["row_id"].to_numpy()[vi_tri_huan_luyen(folds, phan)]
    if not np.isin(rid, duoc_phep).all():
        loi.append(f"{int((~np.isin(rid, duoc_phep)).sum())} dòng thật nằm ngoài phần huấn luyện của {phan} (rò rỉ fold kiểm định)")
    if len(np.unique(rid)) != len(rid):
        loi.append("dòng thật bị lặp row_id")
    if ky_thuat in KHONG_GIU_THAT:
        if len(that):
            loi.append("ROSE (R) không được chứa dòng thật")
    elif len(rid) != len(duoc_phep) or not np.isin(duoc_phep, rid).all():
        loi.append("không đủ toàn bộ dòng thật của phần huấn luyện")
    if len(that) and np.isin(rid, duoc_phep).all():
        goc = X_train.iloc[rid].reset_index(drop=True)
        khac = (that[FEATURES].reset_index(drop=True).astype(str) != goc.astype(str)).any(axis=1)
        if khac.any():
            loi.append(f"{int(khac.sum())} dòng thật có giá trị khác train_clean.csv")
        if (that[TARGET].to_numpy() != y_train[rid]).any():
            loi.append("nhãn của dòng thật khác train_clean.csv")
    if ky_thuat not in TONG_HOP_CO_LOP_0 and (df.loc[df["is_synthetic"] == 1, TARGET] != 1).any():
        loi.append("có mẫu tổng hợp thuộc lớp 0")
    if ky_thuat in CO_TOMEK:
        for c in COT_GIU:
            if not df[c].isin([0, 1]).all():
                loi.append(f"{c} có giá trị khác 0/1")
            elif (df.loc[df[TARGET] == 1, c] != 1).any():
                loi.append(f"{c}: Tomek xóa mẫu lớp 1 (chỉ được xóa lớp 0)")
    dem = {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()}
    if dem != ghi["class_counts"] or int(df["is_synthetic"].sum()) != ghi["n_synthetic"] or len(df) != ghi["rows"]:
        loi.append(f"số dòng {dem}/{int(df['is_synthetic'].sum())} tổng hợp khác manifest {ghi['class_counts']}/{ghi['n_synthetic']}")
    return loi


def kiem_tra_thu_muc(goc):
    """Kiểm tra mọi kỹ thuật đã xuất trong `goc`; trả về (văn bản báo cáo, số lỗi)."""
    goc = Path(goc)
    mf = doc_json(goc / "manifest.json")
    folds = pd.read_csv(goc / "folds.csv")
    X_train, y_train = nap_train()
    dong, so_loi = [f"Kiểm tra {goc}", f"folds.csv: {len(folds):,} dòng, sha256 {mf['folds_sha256']}"], 0
    if sha256_file(goc / "folds.csv") != mf["folds_sha256"]:
        dong.append("FAIL folds.csv: sha256 khác manifest")
        so_loi += 1
    if sha256_van_ban(TRAIN_PATH) != mf["train_clean_sha256"]:
        dong.append("FAIL train_clean.csv: hash khác manifest")
        so_loi += 1
    for kt in SINH_MAU:
        path = goc / kt / "manifest.json"
        if not path.exists():
            continue
        mkt = doc_json(path)
        dong.append(f"\n[{kt}] commit {mkt.get('git_commit')}, thiết bị {mkt.get('device', {}).get('ten')}")
        if mkt["folds_sha256"] != mf["folds_sha256"]:
            dong.append("  FAIL manifest: folds_sha256 khác folds.csv hiện tại")
            so_loi += 1
        for phan in FOLD_PARTS:
            file = duong_dan_phan(goc, kt, phan)
            ghi = mkt["files"].get(phan)
            if ghi is None or not file.exists():
                dong.append(f"  FAIL {phan}: thiếu file hoặc chưa có trong manifest")
                so_loi += 1
                continue
            loi = [] if sha256_file(file) == ghi["sha256"] else ["sha256 khác manifest"]
            loi += kiem_tra_file(doc_phan(goc, kt, phan), kt, phan, folds, X_train, y_train, ghi)
            giu = "".join(f", {c}={ghi[c]}" for c in COT_GIU if c in ghi)
            if "clusters" in ghi:
                giu += f", cụm chọn {ghi['clusters']['so_cum_chon']}/{ghi['clusters']['so_cum']}"
                if ghi.get("canh_bao"):
                    giu += f" ⚠️ {ghi['canh_bao']}"
            dong.append(f"  {'OK  ' if not loi else 'FAIL'} {phan}: {ghi['rows']:,} dòng, lớp {ghi['class_counts']}, "
                        f"tổng hợp {ghi['n_synthetic']:,}{giu}" + "".join(f"\n       - {l}" for l in loi))
            so_loi += bool(loi)
    dong.append(f"\nTổng: {so_loi} lỗi")
    return "\n".join(dong), so_loi

"""Các kỹ thuật cân bằng mức dữ liệu, chỉ áp dụng cho phần huấn luyện (val/test/fold kiểm định giữ nguyên).

Mọi kỹ thuật làm việc trên 17 thuộc tính gốc và trả về giá trị chữ đã giải mã, hợp lệ theo CAT_DOMAIN và
NUM_RANGE. 8 đặc trưng làm giàu được tính SAU khi cân bằng (tao_dac_trung), nên luôn khớp với thuộc tính gốc
của chính mẫu đó. Cost-sensitive và Focal Loss không sinh mẫu nên nằm ở mo_hinh.py / mo_hinh_torch.py.

Giai đoạn 1 (export_balanced.py) gọi can_bang_tho; can_bang giữ giao diện cũ để chạy trực tiếp (kiểm thử).
"""
import numpy as np
import pandas as pd

from cau_hinh import (CAT_COLS, CAT_DOMAIN, CO_TOMEK, CTGAN_EPOCHS, FEATURES, GAN_CAU_HINH, NUM_COLS, RATIO,
                      ROSE_HMULT, ROSE_N_HE_SO, ROSE_P, SEED, TARGET)
from dac_trung import giai_ma_raw, lam_tron, ma_hoa, tao_bo_ma_hoa

TUY_CHON_MAC_DINH = {"ctgan_epochs": CTGAN_EPOCHS, "gan": dict(GAN_CAU_HINH), "gan_mult": None,
                     "rose_n_he_so": ROSE_N_HE_SO, "rose_p": ROSE_P, "rose_hmult": ROSE_HMULT}


def _so_mau_can_sinh(y):
    return max(int(RATIO * (y == 0).sum()) - int((y == 1).sum()), 0)


def _ma_so(X):
    """Biến phân loại → mã số theo thứ tự CAT_DOMAIN (cho SMOTE-NC)."""
    ma = X[FEATURES].copy()
    for c, domain in CAT_DOMAIN.items():
        ma[c] = X[c].map({v: i for i, v in enumerate(domain)}).astype(int)
    return ma


def _smote_nc_moi(X, y, so_moi=None):
    """Mẫu lớp 1 mới của SMOTE-NC trên 17 thuộc tính (imblearn nối mẫu mới sau mẫu gốc)."""
    from imblearn.over_sampling import SMOTENC
    n1 = int((y == 1).sum())
    chien_luoc = RATIO if so_moi is None else {1: n1 + so_moi}
    sampler = SMOTENC(categorical_features=[FEATURES.index(c) for c in CAT_COLS], sampling_strategy=chien_luoc,
                      k_neighbors=5, random_state=SEED)
    Xr, _ = sampler.fit_resample(_ma_so(X).to_numpy(dtype=float), y)
    out = pd.DataFrame(Xr[len(X):], columns=FEATURES)
    for c, domain in CAT_DOMAIN.items():
        out[c] = np.asarray(domain, dtype=object)[out[c].round().astype(int)]
    return lam_tron(out)


def smote_nc(X, y, tc):
    """SMOTE-NC (bài 1, Sadik et al. 2026) trên 17 thuộc tính gốc, k = 5, đến RATIO.

    Trung thành: SMOTE-NC cho dữ liệu hỗn hợp. Lệch: đứng riêng (thí nghiệm "thành phần"), bài kết hợp với CTGAN
    và Focal Loss (xem ctgan_smotenc_focal); general_health thứ bậc nhưng được coi là biến danh nghĩa.
    """
    return _smote_nc_moi(X, y)


def kmeans_smote(X, y, tc):
    """K-Means SMOTE (bài 5, Aouragh et al. 2025) trên 17 thuộc tính đã mã hóa (bộ raw) rồi giải mã.

    Trung thành: imblearn KMeansSMOTE trên dữ liệu đã mã hóa và chuẩn hóa. Lệch: (1) không sinh trên 8 đặc trưng
    dẫn xuất mà tính lại chúng sau khi giải mã, nên mẫu luôn hợp lệ và nhất quán (bản v1 sinh trong không gian có
    đặc trưng dẫn xuất: 100% mẫu tổng hợp có giá trị lẻ); (2) GIẢ ĐỊNH: k = 5, MiniBatchKMeans 50 cụm,
    cluster_balance_threshold = 0,05 như v1, vì bài không ghi tham số.
    """
    from imblearn.over_sampling import KMeansSMOTE
    from sklearn.cluster import MiniBatchKMeans
    bo = tao_bo_ma_hoa("raw").fit(X)
    km = MiniBatchKMeans(n_clusters=50, n_init=3, batch_size=4096, random_state=SEED)
    sampler = KMeansSMOTE(sampling_strategy=RATIO, k_neighbors=5, cluster_balance_threshold=0.05,
                          kmeans_estimator=km, random_state=SEED)
    Zr, _ = sampler.fit_resample(ma_hoa(bo, X), y)
    return giai_ma_raw(bo, Zr[len(X):])


def _nhieu_rose(goc, rng, hmult):
    """Smoothed bootstrap của ROSE: biến số cộng nhiễu N(0, (hmult·h·σ)²), h theo quy tắc Silverman của lớp."""
    lop, moi = goc
    d, n = len(NUM_COLS), len(lop)
    h = hmult * (4 / ((d + 2) * n)) ** (1 / (d + 4))
    for c in NUM_COLS:
        moi[c] = moi[c].astype(float) + rng.normal(0, h * lop[c].astype(float).std(), len(moi))
    return moi


def rose_oversample(X, y, tc):
    """ROSE bản v1: chỉ sinh thêm mẫu lớp 1 đến RATIO, giữ nguyên toàn bộ mẫu gốc (khóa rose_tomek_oversample)."""
    rng = np.random.RandomState(SEED)
    lop1 = X[y == 1]
    can = _so_mau_can_sinh(y)
    moi = lop1.iloc[rng.randint(0, len(lop1), can)].reset_index(drop=True)
    return lam_tron(_nhieu_rose((lop1, moi), rng, 1.0))


def rose_r(X, y, tc):
    """ROSE trung thành với ROSE::ROSE() trong R (Menardi & Torelli, 2014), bài 3 (Lee et al. 2025).

    Sinh MỘT TẬP MỚI N mẫu cho cả hai lớp: số mẫu lớp 1 ~ Binomial(N, p); mỗi mẫu lấy hạt giống ngẫu nhiên trong
    lớp của nó; biến số cộng nhiễu Gauss với băng thông riêng từng lớp (hmult.majo = hmult.mino = hmult); biến phân
    loại giữ nguyên của hạt giống. Toàn bộ đầu ra là mẫu tổng hợp. Lệch: biến số được lam_tron về số nguyên trong
    NUM_RANGE (bài chuẩn hóa rồi để số thực); GIẢ ĐỊNH: N = rose_n_he_so × kích thước phần huấn luyện.
    """
    rng = np.random.RandomState(SEED)
    N = int(round(tc["rose_n_he_so"] * len(y)))
    n1 = int(rng.binomial(1, tc["rose_p"], N).sum())
    phan = []
    for lop_y, so in [(0, N - n1), (1, n1)]:
        lop = X[y == lop_y]
        moi = lop.iloc[rng.randint(0, len(lop), so)].reset_index(drop=True)
        moi = lam_tron(_nhieu_rose((lop, moi), rng, tc["rose_hmult"]))
        moi[TARGET] = lop_y
        phan.append(moi)
    return pd.concat(phan, ignore_index=True)


def _ctgan_moi(X_lop1, so_moi, epochs):
    import torch
    from ctgan import CTGAN
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    gpu = torch.cuda.is_available()
    try:
        model = CTGAN(epochs=epochs, enable_gpu=gpu)
    except TypeError:  # ctgan bản cũ
        model = CTGAN(epochs=epochs, cuda=gpu)
    model.set_random_state(SEED)
    model.fit(X_lop1[FEATURES].reset_index(drop=True), discrete_columns=CAT_COLS)
    return lam_tron(model.sample(so_moi)[FEATURES])


def ctgan(X, y, tc):
    """CTGAN (Xu et al. 2019), thành phần của bài 1, chỉ học trên lớp 1 của phần huấn luyện, sinh đến RATIO.

    Lệch có chủ đích: bài fit CTGAN trên toàn bộ dữ liệu trước khi chia (rò rỉ); ở đây chỉ fit trên phần huấn luyện.
    GIẢ ĐỊNH: epochs = 100 (bài không ghi).
    """
    return _ctgan_moi(X[y == 1], _so_mau_can_sinh(y), tc["ctgan_epochs"])


def gan(X, y, tc):
    """GAN thường (bài 2, Al-Qerem et al. 2026), chỉ học trên lớp 1 của phần huấn luyện.

    gan_mult = None: sinh đến RATIO; gan_mult = k: sinh thêm k × số mẫu lớp 1 (GIẢ ĐỊNH cách hiểu TD-AUG ×k).
    Kiến trúc và tham số: GIẢ ĐỊNH (xem GAN_CAU_HINH), chưa có sota-gans-long.ipynb.
    """
    from gan import GanBang
    n1 = int((y == 1).sum())
    so = _so_mau_can_sinh(y) if tc["gan_mult"] is None else int(tc["gan_mult"] * n1)
    return GanBang(**tc["gan"]).fit(X[y == 1]).sample(so)


def ctgan_smotenc_focal(X, y, tc):
    """Phần dữ liệu của tổ hợp bài 1 (Focal Loss nằm ở mô hình MLP/TabNet).

    GIẢ ĐỊNH thứ tự [CẦN XÁC NHẬN]: CTGAN (fit trên lớp 1) sinh một nửa số mẫu thiếu, sau đó SMOTE-NC chạy trên
    dữ liệu thật + mẫu CTGAN để sinh nửa còn lại, đến RATIO.
    """
    can = _so_mau_can_sinh(y)
    moi_ctgan = _ctgan_moi(X[y == 1], can // 2, tc["ctgan_epochs"])
    X2 = pd.concat([X[FEATURES], moi_ctgan], ignore_index=True)
    y2 = np.r_[y, np.ones(len(moi_ctgan), dtype=int)]
    moi_smote = _smote_nc_moi(X2, y2, so_moi=can - len(moi_ctgan))
    return pd.concat([moi_ctgan, moi_smote], ignore_index=True)


def tomek_giu(du_lieu, X_goc):
    """Tomek Links chỉ xóa lớp 0 (giống unbalanced::ubTomek), chạy lần lượt trên không gian raw và enriched.

    Bộ mã hóa fit trên phần huấn luyện gốc X_goc, giống giai đoạn 2. Trả về {keep_raw, keep_enriched} dạng 0/1.
    Lưu ý: TomekLinks() mặc định khi hai lớp bằng nhau sẽ coi lớp 0 là thiểu số và xóa nhầm lớp 1 (lỗi của v1).
    """
    from imblearn.under_sampling import TomekLinks
    giu = {}
    for fs in ("raw", "enriched"):
        bo = tao_bo_ma_hoa(fs).fit(X_goc)
        tl = TomekLinks(sampling_strategy=[0], n_jobs=-1)
        tl.fit_resample(ma_hoa(bo, du_lieu), du_lieu[TARGET].to_numpy())
        k = np.zeros(len(du_lieu), dtype=int)
        k[tl.sample_indices_] = 1
        giu[f"keep_{fs}"] = k
    return giu


# kỹ thuật → (hàm, có giữ lại mẫu thật không)
BO_LAY_MAU = {"smote_nc": (smote_nc, True), "kmeans_smote": (kmeans_smote, True),
              "rose_tomek": (rose_r, False), "rose_tomek_oversample": (rose_oversample, True),
              "ctgan": (ctgan, True), "gan": (gan, True), "ctgan_smotenc_focal": (ctgan_smotenc_focal, True)}


def can_bang_tho(ky_thuat, X, y, row_id, tuy_chon=None):
    """Cân bằng phần huấn luyện (X gốc, y, row_id trong train_clean.csv) → DataFrame:
    row_id (-1 nếu tổng hợp), is_synthetic, 17 thuộc tính, stroke [, keep_raw, keep_enriched].
    """
    tc = {**TUY_CHON_MAC_DINH, **(tuy_chon or {})}
    X = X[FEATURES].reset_index(drop=True)
    y = np.asarray(y, dtype=int)
    ham, giu_that = BO_LAY_MAU[ky_thuat]
    moi = ham(X, y, tc)
    if TARGET not in moi.columns:
        moi[TARGET] = 1
    moi.insert(0, "is_synthetic", 1)
    moi.insert(0, "row_id", -1)
    phan = [moi]
    if giu_that:
        that = X.copy()
        that[TARGET] = y
        that.insert(0, "is_synthetic", 0)
        that.insert(0, "row_id", np.asarray(row_id, dtype=int))
        phan.insert(0, that)
    out = pd.concat(phan, ignore_index=True)[["row_id", "is_synthetic"] + FEATURES + [TARGET]]
    out[TARGET] = out[TARGET].astype(int)
    if ky_thuat in CO_TOMEK:
        for k, v in tomek_giu(out, X).items():
            out[k] = v
    return out


def chon_cot_giu(df, ky_thuat, feature_set):
    """Lọc theo cột keep_<feature_set> nếu kỹ thuật có Tomek."""
    if ky_thuat in CO_TOMEK:
        df = df[df[f"keep_{feature_set}"] == 1]
    return df.reset_index(drop=True)


def can_bang(ky_thuat, X, y, bo, epochs=CTGAN_EPOCHS, feature_set="enriched", tuy_chon=None):
    """Giao diện cũ: trả về (X đã mã hóa float32, y). `bo` phải được fit trên chính phần huấn luyện X."""
    if ky_thuat not in BO_LAY_MAU:
        return ma_hoa(bo, X), np.asarray(y, dtype=int)
    tc = {"ctgan_epochs": epochs, **(tuy_chon or {})}
    df = chon_cot_giu(can_bang_tho(ky_thuat, X, y, np.arange(len(y)), tc), ky_thuat, feature_set)
    return ma_hoa(bo, df), df[TARGET].to_numpy(dtype=int)

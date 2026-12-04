"""Các kỹ thuật cân bằng mức dữ liệu, chỉ áp dụng cho phần huấn luyện (val/test/fold kiểm định giữ nguyên).

Mọi kỹ thuật làm việc trên 17 thuộc tính gốc và trả về giá trị chữ đã giải mã, hợp lệ theo CAT_DOMAIN và
NUM_RANGE. 8 đặc trưng làm giàu được tính SAU khi cân bằng (tao_dac_trung), nên luôn khớp với thuộc tính gốc
của chính mẫu đó. Cost-sensitive và Focal Loss không sinh mẫu nên nằm ở mo_hinh.py / mo_hinh_torch.py.

Giai đoạn 1 (export_balanced.py) gọi can_bang_tho; can_bang giữ giao diện cũ để chạy trực tiếp (kiểm thử).
"""
import numpy as np
import pandas as pd

from cau_hinh import (CAT_COLS, CAT_DOMAIN, CO_TOMEK, CTGAN_EPOCHS, CTGAN_HE_SO_BAI_1, FEATURES, GAN_CAU_HINH,
                      GAN_X3, NUM_COLS, RATIO, ROSE_HMULT, ROSE_P, SEED, TARGET)
from dac_trung import giai_ma_raw, lam_tron, ma_hoa, tao_bo_ma_hoa

# gan_cache: đường dẫn lưu/nạp generator, để gan và gan_x3 dùng CÙNG một generator cho mỗi phần
TUY_CHON_MAC_DINH = {"ctgan_epochs": CTGAN_EPOCHS, "gan": dict(GAN_CAU_HINH), "gan_cache": None,
                     "rose_p": ROSE_P, "rose_hmult": ROSE_HMULT}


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
    """SMOTE-NC (bài 1, Sadik et al. 2026) trên 17 thuộc tính gốc, k = 5 (mặc định imblearn), đến RATIO.

    Trung thành: SMOTE-NC cho dữ liệu hỗn hợp. Lệch: đứng riêng (thí nghiệm "thành phần"), bài kết hợp với CTGAN
    và Focal Loss (xem ctgan_smotenc_focal); general_health thứ bậc nhưng được coi là biến danh nghĩa.
    """
    return _smote_nc_moi(X, y)


def kmeans_smote(X, y, tc):
    """K-Means SMOTE (bài 5, Aouragh et al. 2025; Douzas et al. 2018) trên 17 thuộc tính đã mã hóa (bộ raw) rồi
    giải mã.

    Trung thành: imblearn KMeansSMOTE trên dữ liệu đã mã hóa và chuẩn hóa, tham số mặc định imblearn
    (sampling_strategy='auto' = 1:1, k_neighbors = 2, MiniBatchKMeans 8 cụm, density_exponent='auto').
    Lệch có chủ đích: (1) không sinh trên 8 đặc trưng dẫn xuất mà tính lại chúng sau khi giải mã (bản v1 sinh trong
    không gian có đặc trưng dẫn xuất: 100% mẫu tổng hợp có giá trị lẻ); (2) cluster_balance_threshold = tỉ lệ đột
    quỵ của phần huấn luyện (≈ 0,054). Với 'auto', ngưỡng = n_cần_sinh / n_tổng / 2 ≈ 0,45 khi cân bằng 1:1, nên
    không cụm nào đạt với tỉ lệ 5,4% (và cả 4,97% của bài 5); ngưỡng bằng tỉ lệ trung bình nghĩa là "chỉ sinh ở
    cụm có tỉ lệ đột quỵ cao hơn mức chung", đúng ý tưởng của Douzas et al. 2018.
    Nếu tc có "thong_ke" (dict) thì ghi vào đó thống kê từng cụm.
    """
    from imblearn.over_sampling import KMeansSMOTE
    bo = tao_bo_ma_hoa("raw").fit(X)
    Z = ma_hoa(bo, X)
    nguong = float((y == 1).mean())
    sampler = KMeansSMOTE(cluster_balance_threshold=nguong, random_state=SEED)
    Zr, _ = sampler.fit_resample(Z, y)
    if tc.get("thong_ke") is not None:
        tc["thong_ke"].update(_thong_ke_cum(sampler, Z, y, nguong, len(Zr) - len(Z)))
    return giai_ma_raw(bo, Zr[len(X):])


def _thong_ke_cum(sampler, Z, y, nguong, so_sinh):
    """Tái lập cách imblearn chọn cụm và chia số mẫu (ceil(n_cần_sinh × trọng số thưa)) để báo cáo từng cụm."""
    import math
    nhan = sampler.kmeans_estimator_.labels_
    n_can = sampler.sampling_strategy_[1]
    k = sampler.nn_k_.n_neighbors
    cum, hop_le, thua = [], [], []
    for c in range(sampler.kmeans_estimator_.n_clusters):
        m = nhan == c
        n, n1 = int(m.sum()), int((y[m] == 1).sum())
        ty_le = n1 / n if n else 0.0
        chon = bool(n and ty_le >= nguong and ty_le * n >= k)
        cum.append({"cum": c, "n": n, "n_stroke": n1, "ty_le_stroke": round(ty_le, 4), "chon": chon, "n_sinh": 0})
        if chon:
            hop_le.append(c)
            thua.append(sampler._find_cluster_sparsity(Z[m & (y == 1)]))
    w = np.asarray(thua) / np.sum(thua)
    for c, wi in zip(hop_le, w):
        cum[c]["n_sinh"] = int(math.ceil(n_can * wi))
    tong = sum(c["n_sinh"] for c in cum)
    if tong != so_sinh:
        raise RuntimeError(f"thống kê cụm K-Means SMOTE lệch: {tong} ≠ {so_sinh} mẫu sinh")
    return {"so_cum": len(cum), "so_cum_chon": len(hop_le), "nguong": round(nguong, 6), "cum": cum}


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
    loại giữ nguyên của hạt giống. Toàn bộ đầu ra là mẫu tổng hợp. Tham số: mặc định ROSE() (N = kích thước phần
    huấn luyện, p = 0,5, hmult = 1). Lệch: biến số được lam_tron về số nguyên trong NUM_RANGE (bài để số thực).
    """
    rng = np.random.RandomState(SEED)
    N = len(y)
    n1 = int(rng.binomial(1, tc["rose_p"], N).sum())
    phan = []
    for lop_y, so in [(0, N - n1), (1, n1)]:
        lop = X[y == lop_y]
        moi = lop.iloc[rng.randint(0, len(lop), so)].reset_index(drop=True)
        moi = lam_tron(_nhieu_rose((lop, moi), rng, tc["rose_hmult"]))
        moi[TARGET] = lop_y
        phan.append(moi)
    return pd.concat(phan, ignore_index=True)


def _ctgan_sinh(df, roi_rac, so_moi, epochs):
    """Fit CTGAN (batch_size mặc định 500) trên df rồi sinh so_moi dòng."""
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
    model.fit(df.reset_index(drop=True), discrete_columns=roi_rac)
    return model.sample(so_moi)


def ctgan(X, y, tc):
    """CTGAN (Xu et al. 2019), thành phần của bài 1, chỉ học trên lớp 1 của phần huấn luyện, sinh đến RATIO.

    Lệch có chủ đích: bài fit CTGAN trên toàn bộ dữ liệu trước khi chia (rò rỉ); ở đây chỉ fit trên phần huấn luyện.
    Tham số: mặc định thư viện ctgan (epochs = 300, batch_size = 500) vì bài không ghi.
    """
    return lam_tron(_ctgan_sinh(X[y == 1][FEATURES], CAT_COLS, _so_mau_can_sinh(y), tc["ctgan_epochs"])[FEATURES])


def gan(X, y, tc):
    """GAN thường (bài 2, Al-Qerem et al. 2026), chỉ học trên lớp 1 của phần huấn luyện.

    Khóa gan: sinh đến RATIO (1:1, dùng trong ma trận). Khóa gan_x3 (TD-AUG theo bài, chỉ paper_models):
    số ca đột quỵ sau tăng cường = 3 × n1, tức sinh thêm 2 × n1. Hai khóa dùng CÙNG một generator cho mỗi phần
    (tc['gan_cache']). Kiến trúc và tham số: GIẢ ĐỊNH (GAN_CAU_HINH), bài không công bố.
    """
    from gan import GanBang
    n1 = int((y == 1).sum())
    so = _so_mau_can_sinh(y) if tc.get("gan_mult") is None else int((tc["gan_mult"] - 1) * n1)
    return GanBang.nap_hoac_fit(tc["gan"], X[y == 1], tc.get("gan_cache")).sample(so)


def ctgan_smotenc_focal(X, y, tc):
    """Phần dữ liệu của tổ hợp bài 1 (Focal Loss α = 0,25, γ = 2 nằm ở mô hình MLP/TabNet).

    Thứ tự theo bài: CTGAN fit trên CẢ HAI LỚP (stroke là cột rời rạc) → sinh thêm → SMOTE-NC trên dữ liệu thật +
    mẫu CTGAN đưa về 1:1. Lệch: (1) CTGAN fit sau khi chia fold, chỉ trên phần huấn luyện (bài fit trước khi chia,
    rò rỉ); (2) CTGAN sinh 1 × số dòng phần huấn luyện (bài ≈ ×13,7, không khả thi). CTGAN dùng mặc định thư viện.
    Mẫu CTGAN có thể thuộc lớp 0 hoặc 1 (nhãn do CTGAN sinh).
    """
    df = X[FEATURES].copy()
    df[TARGET] = y
    moi_ctgan = _ctgan_sinh(df, CAT_COLS + [TARGET], int(round(CTGAN_HE_SO_BAI_1 * len(y))), tc["ctgan_epochs"])
    y_ctgan = moi_ctgan[TARGET].astype(int).to_numpy()
    moi_ctgan = lam_tron(moi_ctgan[FEATURES])
    X2 = pd.concat([X[FEATURES], moi_ctgan], ignore_index=True)
    y2 = np.r_[y, y_ctgan]
    moi_smote = _smote_nc_moi(X2, y2)
    moi_ctgan[TARGET] = y_ctgan
    moi_smote[TARGET] = 1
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
              "ctgan": (ctgan, True), "gan": (gan, True), "gan_x3": (gan, True),
              "ctgan_smotenc_focal": (ctgan_smotenc_focal, True)}


def can_bang_tho(ky_thuat, X, y, row_id, tuy_chon=None):
    """Cân bằng phần huấn luyện (X gốc, y, row_id trong train_clean.csv) → DataFrame:
    row_id (-1 nếu tổng hợp), is_synthetic, 17 thuộc tính, stroke [, keep_raw, keep_enriched].
    """
    tc = {**TUY_CHON_MAC_DINH, **(tuy_chon or {})}
    tc["gan_mult"] = GAN_X3 if ky_thuat == "gan_x3" else None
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

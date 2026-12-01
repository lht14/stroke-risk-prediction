"""Các kỹ thuật cân bằng mức dữ liệu, chỉ áp dụng cho phần huấn luyện (val/test/fold kiểm định giữ nguyên).

Cost-sensitive không sinh mẫu nên nằm ở mo_hinh.py.
"""
import numpy as np
import pandas as pd

from cau_hinh import CAT_COLS, CAT_DOMAIN, FEATURES, NUM_COLS, RATIO, SEED
from dac_trung import lam_tron, ma_hoa


def _so_mau_can_sinh(y):
    return int(RATIO * (y == 0).sum()) - int((y == 1).sum())


def _ghep(X, y, moi):
    return (pd.concat([X, lam_tron(moi[FEATURES])], ignore_index=True),
            np.r_[y, np.ones(len(moi), dtype=int)])


def smote_nc(X, y, bo, epochs):
    """SMOTE-NC trên 17 thuộc tính gốc (biến phân loại đổi sang mã số, lấy mẫu xong thì giải mã)."""
    from imblearn.over_sampling import SMOTENC
    ma = X[FEATURES].copy()
    for c, domain in CAT_DOMAIN.items():
        ma[c] = X[c].map({v: i for i, v in enumerate(domain)}).astype(int)
    sampler = SMOTENC(categorical_features=[FEATURES.index(c) for c in CAT_COLS], sampling_strategy=RATIO,
                      k_neighbors=5, random_state=SEED)
    Xr, yr = sampler.fit_resample(ma.to_numpy(dtype=float), y)
    out = pd.DataFrame(Xr, columns=FEATURES)
    for c, domain in CAT_DOMAIN.items():
        out[c] = np.asarray(domain, dtype=object)[out[c].round().astype(int)]
    return ma_hoa(bo, lam_tron(out)), yr


def kmeans_smote(X, y, bo, epochs):
    """K-Means SMOTE trên không gian đã mã hóa: 50 cụm, ngưỡng cụm 5%."""
    from imblearn.over_sampling import KMeansSMOTE
    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(n_clusters=50, n_init=3, batch_size=4096, random_state=SEED)
    sampler = KMeansSMOTE(sampling_strategy=RATIO, k_neighbors=5, cluster_balance_threshold=0.05,
                          kmeans_estimator=km, random_state=SEED)
    return sampler.fit_resample(ma_hoa(bo, X), y)


def rose_tomek(X, y, bo, epochs):
    """ROSE (Menardi & Torelli, 2014) cho dữ liệu hỗn hợp → mã hóa → Tomek Links.

    Biến phân loại lấy từ mẫu hạt giống lớp 1; biến số cộng nhiễu N(0, (h·σ)²).
    """
    from imblearn.under_sampling import TomekLinks
    rng = np.random.RandomState(SEED)
    lop1 = X[y == 1]
    can = _so_mau_can_sinh(y)
    moi = lop1.iloc[rng.randint(0, len(lop1), can)].reset_index(drop=True)
    d, n = len(NUM_COLS), len(lop1)
    h = (4 / ((d + 2) * n)) ** (1 / (d + 4))
    for c in NUM_COLS:
        moi[c] = moi[c].astype(float) + rng.normal(0, h * lop1[c].astype(float).std(), can)
    Xr, yr = _ghep(X, y, moi)
    return TomekLinks(n_jobs=-1).fit_resample(ma_hoa(bo, Xr), yr)


def ctgan(X, y, bo, epochs):
    """CTGAN (Xu et al., 2019) chỉ học trên lớp 1 của phần huấn luyện."""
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
    model.fit(X.loc[y == 1, FEATURES].reset_index(drop=True), discrete_columns=CAT_COLS)
    Xr, yr = _ghep(X, y, model.sample(_so_mau_can_sinh(y)))
    return ma_hoa(bo, Xr), yr


BO_LAY_MAU = {"smote_nc": smote_nc, "kmeans_smote": kmeans_smote, "rose_tomek": rose_tomek, "ctgan": ctgan}


def can_bang(ky_thuat, X, y, bo, epochs):
    """Trả về (X đã mã hóa float32, y). `bo` phải được fit trên chính phần huấn luyện X."""
    if ky_thuat not in BO_LAY_MAU:
        return ma_hoa(bo, X), y
    Xr, yr = BO_LAY_MAU[ky_thuat](X.reset_index(drop=True), y, bo, epochs)
    return np.ascontiguousarray(Xr, dtype=np.float32), np.asarray(yr, dtype=int)

"""Nạp dữ liệu, tạo đặc trưng và mã hóa theo HangMuc2 (B6–B7); hai bộ đặc trưng raw và enriched."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from cau_hinh import CAT_DOMAIN, FEATURES, NUM_RANGE, SEED, TARGET, TEST_PATH, TRAIN_PATH, VAL_PATH

BINARY_COLS = ["heavy_drinking", "physical_activity", "high_bp", "high_cholesterol",
               "heart_attack", "heart_disease", "asthma", "kidney_disease"]
NOMINAL_COLS = ["employment", "bmi_category", "smoking_status", "diabetes"]
GH_ORDER = {"Excellent": 1, "Very good": 2, "Good": 3, "Fair": 4, "Poor": 5}
AGE_BINS = [17, 44, 54, 64, 74, 80]
RAW_SCALE_COLS = ["age", "physical_health_days", "mental_health_days", "general_health_ord"]
RAW_PASS_COLS = BINARY_COLS + ["sex_male"]
SCALE_COLS = RAW_SCALE_COLS + ["age_group", "comorbidity_count", "lifestyle_risk_score"]
PASS_COLS = RAW_PASS_COLS + ["cardiac_history", "frequent_physical_distress", "frequent_mental_distress",
                             "elderly_hypertension", "poor_self_rated_health"]


def _doc(path):
    df = pd.read_csv(path)
    thieu = set(FEATURES + [TARGET]) - set(df.columns)
    if thieu:
        raise ValueError(f"{path} thiếu cột: {sorted(thieu)}")
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError(f"{path} còn giá trị thiếu")
    for c, domain in CAT_DOMAIN.items():
        la = set(df[c].unique()) - set(domain)
        if la:
            raise ValueError(f"{path}, cột {c} có giá trị lạ: {sorted(la)}")
    return df


def chon_mau(y, sample):
    """Chỉ số dòng (theo vị trí) của mẫu phân tầng `sample` dòng, xáo trộn; giống hệt cách v1 lấy mẫu."""
    if not sample or sample >= len(y):
        return np.arange(len(y))
    s = pd.Series(np.asarray(y), name=TARGET)
    ty_le = sample / len(s)
    idx = pd.concat([g.sample(round(len(g) * ty_le), random_state=SEED) for _, g in s.groupby(s)])
    return idx.sample(frac=1, random_state=SEED).index.to_numpy()


def nap_train():
    """Toàn bộ train_clean.csv; row_id = chỉ số dòng (0-based) trong file."""
    df = _doc(TRAIN_PATH)
    return df[FEATURES].reset_index(drop=True), df[TARGET].to_numpy(dtype=int)


def nap_du_lieu(sample=None):
    """Trả về {tập: (X gốc, y)} và data['row_id'] của train. `sample` lấy mẫu phân tầng train; val/test giữ nguyên."""
    X, y = nap_train()
    rid = chon_mau(y, sample)
    data = {"train": (X.iloc[rid].reset_index(drop=True), y[rid]), "row_id": rid}
    for ten, path in [("val", VAL_PATH), ("test", TEST_PATH)]:
        df = _doc(path)
        data[ten] = (df[FEATURES].reset_index(drop=True), df[TARGET].to_numpy(dtype=int))
    return data


def lam_tron(X):
    """Mẫu tổng hợp có biến số thực → làm tròn và kẹp về miền hợp lệ."""
    X = X.copy()
    for c, (lo, hi) in NUM_RANGE.items():
        X[c] = np.clip(np.round(X[c].astype(float)), lo, hi).astype(int)
    return X


def tao_dac_trung_raw(X):
    """17 thuộc tính gốc, chỉ đổi sang số (Yes/No → 0/1, sex → sex_male, general_health → thứ bậc)."""
    X = X.copy()
    for c in BINARY_COLS:
        X[c] = (X[c] == "Yes").astype(int)
    X["sex_male"] = (X["sex"] == "Male").astype(int)
    X["general_health_ord"] = X["general_health"].map(GH_ORDER).astype(int)
    return X.drop(columns=["sex", "general_health"])


def tao_dac_trung(X):
    """17 thuộc tính gốc + 8 đặc trưng nghiệp vụ; hàm thuần, không học tham số."""
    X = X.copy()
    yes = {c: (X[c] == "Yes").astype(int) for c in BINARY_COLS}
    hut_thuoc = X["smoking_status"].str.startswith("Current").astype(int)
    X["age_group"] = pd.cut(X["age"], bins=AGE_BINS, labels=False).astype(int)
    X["cardiac_history"] = ((yes["heart_attack"] + yes["heart_disease"]) > 0).astype(int)
    X["comorbidity_count"] = (yes["high_bp"] + yes["high_cholesterol"] + (X["diabetes"] == "Yes").astype(int)
                              + yes["heart_disease"] + yes["heart_attack"] + yes["kidney_disease"] + yes["asthma"])
    X["lifestyle_risk_score"] = (hut_thuoc + yes["heavy_drinking"] + (1 - yes["physical_activity"])
                                 + (X["bmi_category"] == "Obese").astype(int))
    X["frequent_physical_distress"] = (X["physical_health_days"] >= 14).astype(int)
    X["frequent_mental_distress"] = (X["mental_health_days"] >= 14).astype(int)
    X["elderly_hypertension"] = ((X["age"] >= 65) & (yes["high_bp"] == 1)).astype(int)
    X["poor_self_rated_health"] = X["general_health"].isin(["Fair", "Poor"]).astype(int)
    for c in BINARY_COLS:
        X[c] = yes[c]
    X["sex_male"] = (X["sex"] == "Male").astype(int)
    X["general_health_ord"] = X["general_health"].map(GH_ORDER).astype(int)
    return X.drop(columns=["sex", "general_health"])


def tao_bo_ma_hoa(feature_set="enriched"):
    """Bộ tạo đặc trưng + mã hóa; luôn fit trên phần huấn luyện gốc (chưa lấy mẫu lại).

    raw: 17 thuộc tính (StandardScaler cho 3 biến số + general_health thứ bậc, one-hot 4 biến danh nghĩa,
    9 biến nhị phân giữ nguyên). enriched: raw + 8 đặc trưng nghiệp vụ của tao_dac_trung.
    """
    if feature_set not in ("raw", "enriched"):
        raise ValueError(feature_set)
    raw = feature_set == "raw"
    enc = ColumnTransformer([
        ("scale", StandardScaler(), RAW_SCALE_COLS if raw else SCALE_COLS),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                 categories=[CAT_DOMAIN[c] for c in NOMINAL_COLS]), NOMINAL_COLS),
        ("binary", "passthrough", RAW_PASS_COLS if raw else PASS_COLS),
    ], verbose_feature_names_out=False)
    return Pipeline([("dac_trung", FunctionTransformer(tao_dac_trung_raw if raw else tao_dac_trung)),
                     ("ma_hoa", enc)])


def ma_hoa(bo, X):
    return np.ascontiguousarray(bo.transform(X[FEATURES]), dtype=np.float32)


def giai_ma_raw(bo, Z):
    """Ngược lại của bộ mã hóa raw: ma trận số (có thể là mẫu nội suy) → 17 thuộc tính gốc hợp lệ.

    Biến số: đảo chuẩn hóa rồi lam_tron. general_health: đảo chuẩn hóa, làm tròn, kẹp 1–5.
    One-hot: argmax trong nhóm. Nhị phân: ≥ 0,5 → Yes/Male.
    """
    enc = bo.named_steps["ma_hoa"]
    ten = list(enc.get_feature_names_out())
    Z = pd.DataFrame(np.asarray(Z, dtype=float), columns=ten)
    so = pd.DataFrame(enc.named_transformers_["scale"].inverse_transform(Z[RAW_SCALE_COLS].to_numpy()),
                      columns=RAW_SCALE_COLS)
    out = pd.DataFrame(index=Z.index)
    for c in NUM_RANGE:
        out[c] = so[c]
    gh = np.clip(np.round(so["general_health_ord"]), 1, 5).astype(int)
    out["general_health"] = np.asarray(list(GH_ORDER), dtype=object)[gh - 1]
    for c in NOMINAL_COLS:
        cot = [f"{c}_{v}" for v in CAT_DOMAIN[c]]
        out[c] = np.asarray(CAT_DOMAIN[c], dtype=object)[Z[cot].to_numpy().argmax(1)]
    for c in BINARY_COLS:
        out[c] = np.where(Z[c] >= 0.5, "Yes", "No")
    out["sex"] = np.where(Z["sex_male"] >= 0.5, "Male", "Female")
    return lam_tron(out[FEATURES])


def kiem_tra_hop_le(X):
    """Danh sách lỗi (rỗng nếu hợp lệ): giá trị ngoài CAT_DOMAIN, biến số không nguyên hoặc ngoài NUM_RANGE."""
    loi = [f"thiếu cột {c}" for c in FEATURES if c not in X.columns]
    if loi:
        return loi
    for c, domain in CAT_DOMAIN.items():
        la = set(X[c].unique()) - set(domain)
        if la:
            loi.append(f"{c}: giá trị lạ {sorted(map(str, la))[:5]}")
    for c, (lo, hi) in NUM_RANGE.items():
        v = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float)
        if np.isnan(v).any() or (v != np.round(v)).any() or (v < lo).any() or (v > hi).any():
            loi.append(f"{c}: có giá trị không nguyên hoặc ngoài [{lo}, {hi}]")
    return loi

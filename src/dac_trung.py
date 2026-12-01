"""Nạp dữ liệu, tạo đặc trưng và mã hóa theo HangMuc2 (B6–B7)."""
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
SCALE_COLS = ["age", "physical_health_days", "mental_health_days", "general_health_ord",
              "age_group", "comorbidity_count", "lifestyle_risk_score"]
PASS_COLS = BINARY_COLS + ["sex_male", "cardiac_history", "frequent_physical_distress",
                           "frequent_mental_distress", "elderly_hypertension", "poor_self_rated_health"]


def nap_du_lieu(sample=None):
    """Trả về {tập: (X gốc, y)}. `sample` lấy mẫu phân tầng train để chạy thử; val/test luôn giữ nguyên."""
    data = {}
    for ten, path in [("train", TRAIN_PATH), ("val", VAL_PATH), ("test", TEST_PATH)]:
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
        if ten == "train" and sample and sample < len(df):
            ty_le = sample / len(df)
            df = pd.concat([g.sample(round(len(g) * ty_le), random_state=SEED) for _, g in df.groupby(TARGET)])
            df = df.sample(frac=1, random_state=SEED)
        data[ten] = (df[FEATURES].reset_index(drop=True), df[TARGET].to_numpy(dtype=int))
    return data


def lam_tron(X):
    """Mẫu tổng hợp có biến số thực → làm tròn và kẹp về miền hợp lệ."""
    X = X.copy()
    for c, (lo, hi) in NUM_RANGE.items():
        X[c] = np.clip(np.round(X[c].astype(float)), lo, hi).astype(int)
    return X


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


def tao_bo_ma_hoa():
    """Bộ tạo đặc trưng + mã hóa; luôn fit trên phần huấn luyện gốc (chưa lấy mẫu lại)."""
    enc = ColumnTransformer([
        ("scale", StandardScaler(), SCALE_COLS),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                 categories=[CAT_DOMAIN[c] for c in NOMINAL_COLS]), NOMINAL_COLS),
        ("binary", "passthrough", PASS_COLS),
    ], verbose_feature_names_out=False)
    return Pipeline([("dac_trung", FunctionTransformer(tao_dac_trung)), ("ma_hoa", enc)])


def ma_hoa(bo, X):
    return np.ascontiguousarray(bo.transform(X[FEATURES]), dtype=np.float32)

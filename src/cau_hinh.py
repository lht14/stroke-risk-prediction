"""Cấu hình chung: đường dẫn, lược đồ dữ liệu, danh sách kỹ thuật và mô hình."""
import json
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
_paths = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
TRAIN_PATH = ROOT / _paths["data"]["brfss_2023_train_clean"]
VAL_PATH = ROOT / _paths["data"]["brfss_2023_val"]
TEST_PATH = ROOT / _paths["data"]["brfss_2023_test"]
OUT_DIR = ROOT / _paths["results"]["mo_hinh_can_bang"]       # kết quả v1 (đã nộp), không ghi đè
OUT_DIR_V2 = ROOT / _paths["results"]["balancing_v2"]
BALANCED_DIR = ROOT / _paths["data"]["balanced"]

RATIO = 1.0           # lớp 1 / lớp 0 sau lấy mẫu (bài không nói gì thì giữ 1.0)
CV_FOLDS = 5          # đánh giá (và out-of-fold cho Stacking)
TUNE_FOLDS = 3        # dò tham số; chia bằng seed khác với CV đánh giá
TUNE_SEED = SEED + 1  # = 43, giữ đúng như v1
# Nguyên tắc: tham số bài báo công bố → dùng đúng; bài không công bố → mặc định của công cụ/thư viện bài dùng.
CTGAN_EPOCHS = 300    # mặc định thư viện ctgan (bài 1 không ghi); batch_size cũng để mặc định = 500
MIN_PRECISION = 0.10  # ngưỡng chấp nhận trong Thuyết minh 8.4

# ROSE: mặc định của ROSE::ROSE() trong R (bài 3 không công bố): N = kích thước train, p = 0.5, hmult = 1
ROSE_P = 0.5
ROSE_HMULT = 1.0

# Bài 1 (Sadik et al. 2026), tham số bài công bố
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0
MLP_BAI_1 = {"hidden": [64], "dropout": 0.2, "lr": 1e-3, "batch_size": 32, "max_epochs": 50, "patience": 5}
# TabNet: bài công bố n_steps, lambda_sparse, virtual_batch_size, batch_size, lr; còn lại mặc định pytorch-tabnet
# (n_d = n_a = 8, gamma = 1.3, max_epochs = 200, patience = 10)
TABNET_BAI_1 = {"n_steps": 5, "lambda_sparse": 1e-4, "virtual_batch_size": 128, "batch_size": 1024, "lr": 1e-3}
CTGAN_HE_SO_BAI_1 = 1.0  # CTGAN sinh thêm 1 × số dòng train (bài ≈ ×13,7, không khả thi với 190k dòng)
GAN_X3 = 3               # TD-AUG (bài 2): số ca đột quỵ sau tăng cường = 3 × n1

# GAN thường (bài 2). GIẢ ĐỊNH: toàn bộ cấu hình dưới đây vì chưa có sota-gans-long.ipynb
GAN_CAU_HINH = {"z_dim": 64, "hidden": [256, 256], "epochs": 300, "batch_size": 256, "lr": 2e-4,
                "betas": [0.5, 0.999], "dropout": 0.3, "tau": 0.2}

# khóa dòng lệnh → tên hiển thị; thứ tự này là thứ tự trong bảng tổng hợp
KY_THUAT = {
    "no_balancing": "Không cân bằng",
    "cost_sensitive": "Cost-sensitive",
    "rose_tomek": "ROSE (R) + Tomek",
    "rose_tomek_oversample": "ROSE oversample + Tomek",
    "kmeans_smote": "K-Means SMOTE",
    "ctgan": "GAN – CTGAN",
    "smote_nc": "SMOTE-NC",
    "gan": "GAN thường",
    "gan_x3": "GAN thường TD-AUG ×3",
    "focal_loss": "Focal Loss",
    "ctgan_smotenc_focal": "CTGAN + SMOTE-NC + Focal",
}
BI_DANH = {"khong_can_bang": "no_balancing"}  # để lệnh v1 vẫn chạy được
# kỹ thuật sinh mẫu: dữ liệu lấy từ data/balanced/<technique>/ (giai đoạn 1)
SINH_MAU = ["smote_nc", "kmeans_smote", "rose_tomek", "rose_tomek_oversample", "ctgan", "gan", "gan_x3", "ctgan_smotenc_focal"]
CHI_BAI_BAO = ["gan_x3"]  # chỉ chạy trong paper_models, không thuộc ma trận 4 trường hợp
# kỹ thuật có lọc Tomek: file chứa cột keep_raw/keep_enriched
CO_TOMEK = ["rose_tomek", "rose_tomek_oversample"]
# cân bằng ở mức hàm mất mát / trọng số: không sinh mẫu
COST_SENSITIVE = ["cost_sensitive"]
FOCAL = ["focal_loss", "ctgan_smotenc_focal"]

BAI_BAO = {
    "smote_nc": "Sadik et al., 2026", "ctgan": "Sadik et al., 2026", "focal_loss": "Sadik et al., 2026",
    "ctgan_smotenc_focal": "Sadik et al., 2026", "gan": "Al-Qerem et al., 2026", "gan_x3": "Al-Qerem et al., 2026",
    "rose_tomek": "Lee, Jeon, Seo, 2025", "rose_tomek_oversample": "Lee, Jeon, Seo, 2025",
    "cost_sensitive": "Ding et al., 2025", "kmeans_smote": "Aouragh, Bahaj, Toufik, 2025",
}

MO_HINH = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "KNN",
    "adaboost": "AdaBoost",
    "stacking": "Stacking",
    "xgboost": "XGBoost",
    "logistic_regression": "Logistic Regression",
    "elastic_net": "Elastic Net",
    "linear_svm": "Linear SVM",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "gaussian_nb": "Gaussian NB",
    "gradient_boosting": "Gradient Boosting",
    "mlp": "MLP",
    "dnn": "DNN",
    "cnn_1d": "CNN 1D",
    "tabnet": "TabNet",
}
MO_HINH_CHUNG = ["decision_tree", "random_forest", "knn", "adaboost", "stacking"]
MO_HINH_CON = ["decision_tree", "random_forest", "knn", "adaboost"]  # Stacking chỉ dùng 4 mô hình này
MO_HINH_TORCH = ["mlp", "dnn", "cnn_1d", "tabnet"]
# MLP trong ma trận 4 trường hợp (nhóm chung): Focal Loss của bài 1 và baseline MLP BCE thường; cả hai dùng
# kiến trúc MLP của bài 1, nên khác biệt chỉ đến từ hàm mất mát / dữ liệu
MLP_MA_TRAN = ["no_balancing", "focal_loss", "ctgan_smotenc_focal"]
# nhóm mô hình theo bài báo (Bước 3), chỉ chạy với bộ enriched
MO_HINH_BAI_BAO = {
    "focal_loss": ["mlp", "tabnet"],
    "ctgan_smotenc_focal": ["mlp", "tabnet"],
    "gan": ["linear_svm", "logistic_regression"],
    "gan_x3": ["decision_tree", "knn", "random_forest", "linear_svm", "logistic_regression"],
    "rose_tomek": ["linear_svm", "elastic_net", "xgboost", "dnn", "cnn_1d"],
    "rose_tomek_oversample": ["linear_svm", "elastic_net", "xgboost", "dnn", "cnn_1d"],
    "cost_sensitive": ["xgboost", "logistic_regression", "lightgbm", "catboost", "gaussian_nb", "mlp"],
    "kmeans_smote": ["linear_svm", "gradient_boosting"],
}

# ô N/A: KNN không nhận trọng số lớp; Focal Loss không áp dụng được cho 5 mô hình chung.
# Mô hình N/A vẫn huấn luyện nếu là mô hình con của Stacking (KNN), bảng ghi N/A
NA = {("cost_sensitive", "knn")} | {(kt, m) for kt in FOCAL for m in MO_HINH_CHUNG}

FEATURE_SETS = ["raw", "enriched"]
FOLD_PARTS = [f"tune_{k}" for k in range(TUNE_FOLDS)] + [f"cv_{k}" for k in range(CV_FOLDS)] + ["full"]

TARGET = "stroke"
FEATURES = ["age", "sex", "employment", "bmi_category", "smoking_status", "heavy_drinking",
            "physical_activity", "high_bp", "high_cholesterol", "diabetes", "heart_attack",
            "heart_disease", "asthma", "kidney_disease", "general_health",
            "physical_health_days", "mental_health_days"]
NUM_RANGE = {"age": (18, 80), "physical_health_days": (0, 30), "mental_health_days": (0, 30)}
NUM_COLS = list(NUM_RANGE)
YN = ["No", "Yes"]
CAT_DOMAIN = {
    "sex": ["Female", "Male"],
    "employment": ["A homemaker", "A student", "Employed for wages", "Out of work for 1 year or more",
                   "Out of work for less than 1 year", "Retired", "Self-employed", "Unable to work"],
    "bmi_category": ["Underweight", "Normal weight", "Overweight", "Obese"],
    "smoking_status": ["Never smoked", "Former smoker", "Current smoker - some days",
                       "Current smoker - every day"],
    "heavy_drinking": YN, "physical_activity": YN, "high_bp": YN, "high_cholesterol": YN,
    "diabetes": ["No", "No, pre-diabetes/borderline", "Yes, only during pregnancy", "Yes"],
    "heart_attack": YN, "heart_disease": YN, "asthma": YN, "kidney_disease": YN,
    "general_health": ["Excellent", "Very good", "Good", "Fair", "Poor"],
}
CAT_COLS = list(CAT_DOMAIN)
ENRICHED_COLS = ["age_group", "cardiac_history", "comorbidity_count", "lifestyle_risk_score",
                 "frequent_physical_distress", "frequent_mental_distress", "elderly_hypertension",
                 "poor_self_rated_health"]

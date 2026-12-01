"""Cấu hình chung: đường dẫn, lược đồ dữ liệu, danh sách kỹ thuật và mô hình."""
import json
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
_paths = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
TRAIN_PATH = ROOT / _paths["data"]["brfss_2023_train_clean"]
VAL_PATH = ROOT / _paths["data"]["brfss_2023_val"]
TEST_PATH = ROOT / _paths["data"]["brfss_2023_test"]
OUT_DIR = ROOT / _paths["results"]["mo_hinh_can_bang"]

RATIO = 1.0           # lớp 1 / lớp 0 sau lấy mẫu
CV_FOLDS = 5          # đánh giá (và out-of-fold cho Stacking)
TUNE_FOLDS = 3        # dò tham số; chia bằng seed khác với CV đánh giá
CTGAN_EPOCHS = 100
MIN_PRECISION = 0.10  # ngưỡng chấp nhận trong Thuyết minh 8.4

# khóa dòng lệnh → tên hiển thị
KY_THUAT = {
    "khong_can_bang": "Không cân bằng",
    "cost_sensitive": "Cost-sensitive",
    "rose_tomek": "ROSE + Tomek Links",
    "kmeans_smote": "K-Means SMOTE",
    "ctgan": "GAN – CTGAN",
    "smote_nc": "SMOTE-NC",
}
MO_HINH = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "KNN",
    "adaboost": "AdaBoost",
    "stacking": "Stacking",
}
MO_HINH_CON = ["decision_tree", "random_forest", "knn", "adaboost"]
# KNN không nhận class_weight/sample_weight: vẫn huấn luyện để làm mô hình con của Stacking, bảng ghi N/A
NA = {("cost_sensitive", "knn")}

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

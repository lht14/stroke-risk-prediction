"""Chuyển NHANES 2017–2023 (bản decoded, nhãn tiếng Việt) sang lược đồ 17 cột BRFSS mà dashboard v2 nhận.

Không dùng data/nhanes_stroke_cleaned.csv: tên các cột bệnh tim của file đó lệch một cột (cột tên
congestive_heart_failure thực ra là arthritis, ..., cột tên heart_attack thực ra là angina), đã đối chiếu theo
participant_id với bản decoded.

Chạy từ thư mục gốc repo:  python dashboard/chuyen_nhanes.py
Kết quả: data/nhanes_cho_dashboard.csv (17 đặc trưng + stroke), tải lên ở dashboard → "Tệp CSV hồ sơ".

9 cột ánh xạ được từ NHANES: age, sex, bmi_category, smoking_status, heavy_drinking, high_bp, diabetes,
heart_attack, heart_disease. 8 cột NHANES không có (employment, physical_activity, high_cholesterol, asthma,
kidney_disease, general_health, physical_health_days, mental_health_days) được điền bằng giá trị phổ biến nhất
(mode) của train_clean.csv, nên mô hình gần như chỉ dựa vào 9 cột trên. Đây là phép thử chuyển miền
(BRFSS → NHANES), không phải đánh giá công bằng của mô hình.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cau_hinh import FEATURES, NUM_RANGE, TARGET, TRAIN_PATH  # noqa: E402
from dac_trung import kiem_tra_hop_le  # noqa: E402

NGUON = ROOT / "NHANES_2017_2023-DATA VERIFICATION" / "NHANES_2017_2023" / "nhanes_2017_2023_stroke_decoded.csv"
DICH = ROOT / "data" / "nhanes_cho_dashboard.csv"

# Tần suất uống trong 12 tháng → số ngày uống / tuần; "Từ chối trả lời"/"Không biết" → NaN
NGAY_UONG_MOI_TUAN = {"Hằng ngày": 7, "Gần như hằng ngày": 5.5, "3–4 lần/tuần": 3.5, "2 lần/tuần": 2,
                      "1 lần/tuần": 1, "2–3 lần/tháng": 2.5 / 4.33, "1 lần/tháng": 1 / 4.33,
                      "7–11 lần/năm": 9 / 52, "3–6 lần/năm": 4.5 / 52, "1–2 lần/năm": 1.5 / 52}
HUT_THUOC = {"Hằng ngày": "Current smoker - every day", "Thỉnh thoảng": "Current smoker - some days",
             "Hiện không hút": "Former smoker"}
TIEU_DUONG = {"Có": "Yes", "Không": "No", "Tiền đái tháo đường (borderline)": "No, pre-diabetes/borderline"}
KHONG_CO = ["employment", "physical_activity", "high_cholesterol", "asthma", "kidney_disease",
            "general_health", "physical_health_days", "mental_health_days"]


def co(s):
    """"Có" → Yes; "Không" và "Không biết" → No."""
    return np.where(s == "Có", "Yes", "No")


def chuyen(n: pd.DataFrame, mode: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=n.index)
    lo, hi = NUM_RANGE["age"]
    out["age"] = n["age"].round().clip(lo, hi).astype(int)
    out["sex"] = n["sex"].map({"Nam": "Male", "Nữ": "Female"})
    out["bmi_category"] = pd.cut(n["bmi"], [0, 18.5, 25, 30, np.inf], right=False,
                                 labels=["Underweight", "Normal weight", "Overweight", "Obese"]).astype(str)
    # smoked_100_cigarettes = "Có" với mọi dòng; chưa từng hút 100 điếu thì là "Never smoked"
    out["smoking_status"] = np.where(n["smoked_100_cigarettes"] == "Có",
                                     n["smoking_frequency"].map(HUT_THUOC), "Never smoked")
    # Định nghĩa BRFSS: nam > 14 ly/tuần, nữ > 7 ly/tuần; thiếu số ly → No
    ly_tuan = n["alcohol_frequency"].map(NGAY_UONG_MOI_TUAN) * n["average_alcohol_drinks"]
    out["heavy_drinking"] = np.where(ly_tuan > np.where(n["sex"] == "Nam", 14, 7), "Yes", "No")
    # NHANES đo huyết áp, BRFSS hỏi "đã được chẩn đoán": dùng ngưỡng 140/90
    out["high_bp"] = np.where((n["systolic_bp_mmhg"] >= 140) | (n["diastolic_bp_mmhg"] >= 90), "Yes", "No")
    out["diabetes"] = n["diabetes"].map(TIEU_DUONG)
    out["heart_attack"] = co(n["heart_attack"])
    # BRFSS heart_disease = "bệnh mạch vành hoặc đau thắt ngực"
    out["heart_disease"] = np.where((n["coronary_heart_disease"] == "Có") | (n["angina"] == "Có"), "Yes", "No")
    for c in KHONG_CO:
        out[c] = mode[c]
    out[TARGET] = n["stroke"].astype(int)
    return out[FEATURES + [TARGET]]


def tao_du_lieu():
    """Đọc NHANES decoded, chuyển sang lược đồ BRFSS. Trả về (DataFrame, mode đã dùng). Dashboard gọi hàm này."""
    n = pd.read_csv(NGUON, encoding="utf-8-sig")
    train = pd.read_csv(TRAIN_PATH, usecols=KHONG_CO)
    mode = {c: train[c].mode().iloc[0] for c in KHONG_CO}
    out = chuyen(n, mode)
    loi = kiem_tra_hop_le(out)
    if loi or out.isna().any().any():
        raise ValueError(f"Dữ liệu sau chuyển đổi chưa hợp lệ: {loi or out.columns[out.isna().any()].tolist()}")
    return out, mode


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252, không in được tiếng Việt
    out, mode = tao_du_lieu()
    out.to_csv(DICH, index=False, encoding="utf-8-sig")
    print(f"Đã ghi {DICH.relative_to(ROOT)}: {len(out)} dòng, tỉ lệ đột quỵ {out[TARGET].mean():.2%}")
    print("Cột điền bằng mode của train:", mode)
    for c in ["sex", "bmi_category", "smoking_status", "heavy_drinking", "high_bp", "diabetes",
              "heart_attack", "heart_disease"]:
        print(f"  {c}: {out[c].value_counts().to_dict()}")


if __name__ == "__main__":
    main()

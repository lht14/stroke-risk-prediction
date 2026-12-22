"""Dashboard nguy cơ đột quỵ v2: dùng mô hình tốt nhất của nhóm, CatBoost + Cost-sensitive + bộ đặc trưng enriched.

Chạy từ thư mục gốc repo:  streamlit run dashboard/app_v2.py
Cần chạy trước (một lần):  python dashboard/huan_luyen_mo_hinh.py   → tạo dashboard/model/

Mọi xác suất trong dashboard do chính mô hình đã huấn luyện (file .cbm) tính ra tại chỗ, sau khi dữ liệu đi qua
bộ tạo đặc trưng + mã hóa enriched đã fit lúc huấn luyện; không đọc kết quả cố định. Lý do của từng hồ sơ lấy từ
giá trị SHAP của CatBoost, gộp các cột đã mã hóa về yếu tố nghiệp vụ.
"""
import html
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cau_hinh import CAT_DOMAIN, FEATURES, NUM_RANGE, OUT_DIR_V2, TARGET, TEST_PATH  # noqa: E402
from dac_trung import AGE_BINS, BINARY_COLS, NOMINAL_COLS, kiem_tra_hop_le, ma_hoa, tao_dac_trung  # noqa: E402
from danh_gia import do_tai_nguong, do_xep_hang  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chuyen_nhanes  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parent / "model"
KQ_BAO_CAO = OUT_DIR_V2 / "paper_models" / "cost_sensitive" / "catboost.json"
TONG_HOP_PATH = OUT_DIR_V2 / "summary" / "results.csv"
TEN_PHUONG_AN = "CatBoost + Cost-sensitive + đặc trưng enriched"

# ================================================================ CHỌN DỮ LIỆU MẶC ĐỊNH
# Dữ liệu dashboard hiển thị khi vừa mở (và khi chọn "Tải tệp CSV" mà chưa tải tệp nào).
# Chỉ cần đổi MỘT dòng DU_LIEU_MAC_DINH bên dưới, lưu file rồi tải lại trang (F5):
#
#   Trường hợp 1 - NHANES 2017–2023 (kiểm định ngoài, 3.863 hồ sơ):
#       DU_LIEU_MAC_DINH = "NHANES"
#       → đọc NHANES_2017_2023-DATA VERIFICATION/NHANES_2017_2023/nhanes_2017_2023_stroke_decoded.csv,
#         chuyển sang 17 cột BRFSS bằng dashboard/chuyen_nhanes.py
#
#   Trường hợp 2 - Tập kiểm thử BRFSS 2023 (test.csv, 30.904 hồ sơ, như bản gốc):
#       DU_LIEU_MAC_DINH = "BRFSS"
#       → đọc data/cdc_brfss_2023/test.csv
#
# Trên giao diện vẫn đổi qua lại được ở 📊 Tổng quan số liệu → "Dữ liệu đầu vào (Input)".
DU_LIEU_MAC_DINH = "NHANES"   # "NHANES" hoặc "BRFSS"

NHAN_TUOI = [f"{a + 1}–{b}" for a, b in zip(AGE_BINS[:-1], AGE_BINS[1:])]
MUC = ["Cao", "Trung bình", "Thấp"]
MAU_MUC = ["#dc3c3d", "#f18a59", "#0aac23"]
XANH, DO = "#257de0", "#dc3c3d"
HANH_DONG = {
    "Cao": "Ưu tiên liên hệ tư vấn và tầm soát sớm; rà soát huyết áp, đường huyết, mỡ máu.",
    "Trung bình": "Đưa vào danh sách theo dõi định kỳ; nhắc lịch khám sức khỏe.",
    "Thấp": "Chăm sóc thường quy; truyền thông phòng ngừa chung.",
}

VI = {  # nhãn tiếng Việt cho giá trị danh mục (chỉ để hiển thị)
    "Female": "Nữ", "Male": "Nam", "Yes": "Có", "No": "Không",
    "Excellent": "Rất tốt", "Very good": "Tốt", "Good": "Khá", "Fair": "Trung bình", "Poor": "Kém",
    "Underweight": "Thiếu cân", "Normal weight": "Bình thường", "Overweight": "Thừa cân", "Obese": "Béo phì",
    "Never smoked": "Chưa từng hút", "Former smoker": "Đã bỏ thuốc",
    "Current smoker - some days": "Đang hút (thỉnh thoảng)", "Current smoker - now smokes every day": "Đang hút (hằng ngày)",
    "No, pre-diabetes/borderline": "Tiền đái tháo đường", "Yes, only during pregnancy": "Chỉ khi mang thai",
    "A homemaker": "Nội trợ", "A student": "Sinh viên", "Employed for wages": "Làm công ăn lương",
    "Out of work for 1 year or more": "Thất nghiệp ≥ 1 năm", "Out of work for less than 1 year": "Thất nghiệp < 1 năm",
    "Retired": "Nghỉ hưu", "Self-employed": "Tự kinh doanh", "Unable to work": "Mất khả năng lao động",
}
TEN_COT = {
    "age": "Tuổi", "sex": "Giới tính", "employment": "Nghề nghiệp", "bmi_category": "Phân loại BMI",
    "smoking_status": "Hút thuốc", "heavy_drinking": "Uống rượu nhiều", "physical_activity": "Có vận động thể lực",
    "high_bp": "Tăng huyết áp", "high_cholesterol": "Cholesterol cao", "diabetes": "Đái tháo đường",
    "heart_attack": "Từng nhồi máu cơ tim", "heart_disease": "Bệnh mạch vành", "asthma": "Hen suyễn",
    "kidney_disease": "Bệnh thận", "general_health": "Sức khỏe tự đánh giá",
    "physical_health_days": "Số ngày sức khỏe thể chất kém", "mental_health_days": "Số ngày sức khỏe tinh thần kém",
}
# Gộp 41 cột đã mã hóa về yếu tố nghiệp vụ để diễn giải SHAP
NHOM_YEU_TO = {
    "age": "tuoi", "age_group": "tuoi", "elderly_hypertension": "cao_tuoi_tang_ha",
    "general_health_ord": "general_health", "poor_self_rated_health": "general_health",
    "physical_health_days": "physical_health_days", "frequent_physical_distress": "physical_health_days",
    "mental_health_days": "mental_health_days", "frequent_mental_distress": "mental_health_days",
    "comorbidity_count": "so_benh_nen", "lifestyle_risk_score": "loi_song",
    "heart_attack": "tim_mach", "heart_disease": "tim_mach", "cardiac_history": "tim_mach", "sex_male": "sex",
}
TEN_YEU_TO = {
    "tuoi": "Tuổi", "cao_tuoi_tang_ha": "≥ 65 tuổi kèm tăng huyết áp", "so_benh_nen": "Số bệnh nền",
    "loi_song": "Điểm lối sống nguy cơ", "tim_mach": "Tiền sử tim mạch", **TEN_COT,
}


def vi(v):
    return VI.get(v, v)


def nhom_cua(cot):
    if cot in NHOM_YEU_TO:
        return NHOM_YEU_TO[cot]
    for c in NOMINAL_COLS:
        if cot.startswith(c + "_"):
            return c
    return cot


# ---------------------------------------------------------------- mô hình
@st.cache_resource
def nap_mo_hinh():
    thieu = [f for f in ("catboost_cost_sensitive_enriched.cbm", "bo_ma_hoa_enriched.joblib", "thong_tin_mo_hinh.json")
             if not (MODEL_DIR / f).exists()]
    if thieu:
        st.error(f"Chưa có mô hình trong dashboard/model ({', '.join(thieu)}). "
                 "Chạy trước: `python dashboard/huan_luyen_mo_hinh.py`")
        st.stop()
    model = CatBoostClassifier()
    model.load_model(str(MODEL_DIR / "catboost_cost_sensitive_enriched.cbm"))
    bo = joblib.load(MODEL_DIR / "bo_ma_hoa_enriched.joblib")
    info = json.loads((MODEL_DIR / "thong_tin_mo_hinh.json").read_text(encoding="utf-8"))
    ten = info["ten_dac_trung"]
    nhom = [nhom_cua(c) for c in ten]
    khoa = list(dict.fromkeys(nhom))
    gop = np.zeros((len(ten), len(khoa)))  # ma trận gộp cột mã hóa → yếu tố
    for i, g in enumerate(nhom):
        gop[i, khoa.index(g)] = 1.0
    return model, bo, info, khoa, gop


def chuan_hoa_dau_vao(df):
    """Kiểm tra và chuẩn hóa dữ liệu đầu vào theo đúng lược đồ huấn luyện. Trả về (df, danh sách lỗi)."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for c in CAT_DOMAIN:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()
    loi = kiem_tra_hop_le(df)
    if loi:
        return df, loi
    for c in NUM_RANGE:
        df[c] = pd.to_numeric(df[c]).round().astype(int)
    if TARGET in df.columns:
        y = pd.to_numeric(df[TARGET], errors="coerce")
        if y.isna().any() or not set(y.unique()) <= {0, 1}:
            df = df.drop(columns=TARGET)  # nhãn không hợp lệ thì bỏ, vẫn dự đoán được
        else:
            df[TARGET] = y.astype(int)
    return df.reset_index(drop=True), []


def du_doan(df):
    """Tiền xử lý enriched → xác suất từ mô hình + SHAP gộp theo yếu tố nghiệp vụ."""
    model, bo, _, khoa, gop = nap_mo_hinh()
    X = ma_hoa(bo, df[FEATURES])
    p = model.predict_proba(X)[:, list(model.classes_).index(1)]
    shap = model.get_feature_importance(Pool(X), type="ShapValues")[:, :-1]
    return p, pd.DataFrame(shap @ gop, columns=khoa)


def mo_ta_yeu_to(k, r):
    """Câu mô tả giá trị của yếu tố k ở hồ sơ r (Series có FEATURES + so_benh_nen + loi_song)."""
    if k == "tuoi":
        return f"Tuổi {int(r['age'])}"
    if k == "cao_tuoi_tang_ha":
        return "≥ 65 tuổi kèm tăng huyết áp" if (r["age"] >= 65 and r["high_bp"] == "Yes") else "Không thuộc nhóm ≥ 65 tuổi có tăng huyết áp"
    if k == "so_benh_nen":
        return f"{int(r['so_benh_nen'])} bệnh nền"
    if k == "loi_song":
        return f"Điểm lối sống nguy cơ {int(r['loi_song'])}/4"
    if k == "tim_mach":
        co = [TEN_COT[c].lower() for c in ("heart_attack", "heart_disease") if r[c] == "Yes"]
        return "Tiền sử tim mạch: " + (", ".join(co) if co else "không")
    if k in ("physical_health_days", "mental_health_days"):
        return f"{TEN_COT[k]}: {int(r[k])}/30"
    return f"{TEN_COT[k]}: {vi(r[k])}"


def ly_do_chinh(df, shap, so=3):
    """Chuỗi các yếu tố làm tăng nguy cơ nhiều nhất của từng hồ sơ."""
    S = shap.to_numpy()
    thu_tu = np.argsort(-S, axis=1)[:, :so]
    khoa = shap.columns
    ban_ghi = df.to_dict("records")
    out = []
    for i, r in enumerate(ban_ghi):
        ds = [mo_ta_yeu_to(khoa[j], r) for j in thu_tu[i] if S[i, j] > 0]
        out.append(" · ".join(ds) if ds else "Không có yếu tố nổi bật làm tăng nguy cơ")
    return out


@st.cache_data(show_spinner="Mô hình đang tính xác suất và lý do…")
def xu_ly(du_lieu: bytes, ten_nguon: str):
    df, loi = chuan_hoa_dau_vao(pd.read_csv(io.BytesIO(du_lieu)))
    if loi:
        return None, None, loi
    p, shap = du_doan(df)
    them = tao_dac_trung(df[FEATURES])
    df.insert(0, "ma_ho_so", np.arange(1, len(df) + 1))
    df["xac_suat"] = p
    df["so_benh_nen"] = them["comorbidity_count"].to_numpy()
    df["loi_song"] = them["lifestyle_risk_score"].to_numpy()
    df["nhom_tuoi"] = pd.Categorical(pd.cut(df["age"], bins=AGE_BINS, labels=NHAN_TUOI).astype(str), NHAN_TUOI, ordered=True)
    df["hut_thuoc"] = np.where(df["smoking_status"].str.startswith("Current"), "Yes", "No")
    df["beo_phi"] = np.where(df["bmi_category"] == "Obese", "Yes", "No")
    df["ly_do"] = ly_do_chinh(df, shap)
    return df, shap, []


def gan_muc(p, nguong):
    return pd.Categorical(np.select([p >= nguong, p >= min(0.5, nguong)], MUC[:2], MUC[2]), MUC, ordered=True)


# ---------------------------------------------------------------- biểu đồ dùng chung
def duong_tham_chieu(gia_tri, truc="x", nhan="", dinh_dang=".1%"):
    d = pd.DataFrame({"v": [gia_tri], "nhan": [nhan]})
    return alt.Chart(d).mark_rule(strokeDash=[4, 4], color="#666666", strokeWidth=1.5).encode(
        **{truc: "v:Q"}, tooltip=[alt.Tooltip("nhan:N", title="Tham chiếu"), alt.Tooltip("v:Q", title="Giá trị", format=dinh_dang)])


def bieu_do_shap(d):
    """d: cột yeu_to, dong_gop (SHAP, log-odds), mo_ta. Đỏ = tăng nguy cơ, xanh = giảm."""
    d = d.assign(huong=np.where(d["dong_gop"] > 0, "Tăng nguy cơ", "Giảm nguy cơ"))
    return alt.Chart(d).mark_bar(cornerRadiusEnd=3, size=18).encode(
        x=alt.X("dong_gop:Q", title="Mức đóng góp vào nguy cơ (SHAP, log-odds)"),
        y=alt.Y("mo_ta:N", title=None, sort=alt.EncodingSortField("dong_gop", op="sum", order="descending"),
                axis=alt.Axis(labelLimit=360, labelOverlap=False)),
        color=alt.Color("huong:N", scale=alt.Scale(domain=["Tăng nguy cơ", "Giảm nguy cơ"], range=[DO, XANH]), legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[alt.Tooltip("mo_ta:N", title="Yếu tố"), alt.Tooltip("dong_gop:Q", title="Đóng góp", format="+.3f")],
    ).properties(height=34 * len(d))


def ma_tran_nham_lan(m):
    d = pd.DataFrame([{"thuc_te": "Đột quỵ", "du_bao": "Cảnh báo", "so": m["TP"], "loai": "TP"},
                      {"thuc_te": "Đột quỵ", "du_bao": "Không cảnh báo", "so": m["FN"], "loai": "FN"},
                      {"thuc_te": "Không đột quỵ", "du_bao": "Cảnh báo", "so": m["FP"], "loai": "FP"},
                      {"thuc_te": "Không đột quỵ", "du_bao": "Không cảnh báo", "so": m["TN"], "loai": "TN"}])
    o = alt.Chart(d).mark_rect(stroke="white", strokeWidth=2, cornerRadius=4).encode(
        x=alt.X("du_bao:N", title="Dự báo", sort=["Cảnh báo", "Không cảnh báo"], axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("thuc_te:N", title="Thực tế", sort=["Đột quỵ", "Không đột quỵ"]),
        color=alt.Color("so:Q", scale=alt.Scale(type="symlog", range=["#cce3fd", "#1757ac"]), legend=None),
        tooltip=[alt.Tooltip("loai:N", title="Ô"), alt.Tooltip("so:Q", title="Số hồ sơ", format=",")])
    chu = o.mark_text(fontSize=16, fontWeight="bold").encode(text=alt.Text("so:Q", format=","), color=alt.value("#191919"))
    return (o + chu).properties(height=230)


# ---------------------------------------------------------------- giao diện
CSS = """<style>
.block-container{padding-top:3rem;padding-bottom:2.5rem;max-width:1440px}
/* ---- thanh bên: thương hiệu + menu nút bo góc ---- */
section[data-testid="stSidebar"]{border-right:1px solid #e3e8ef}
.thuong-hieu{display:flex;align-items:center;gap:10px;padding:4px 2px 14px;border-bottom:1px solid #e3e8ef;margin-bottom:14px}
.thuong-hieu .bieu-tuong{font-size:1.9rem;line-height:1}
.thuong-hieu .ten{font-weight:700;font-size:1.08rem;color:#1f2a37}
.thuong-hieu .phu{font-size:.78rem;color:#5b6b7f}
.nhan-menu{font-size:.72rem;font-weight:700;letter-spacing:.06em;color:#7a8799;text-transform:uppercase;margin:0 0 6px 4px}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"]{gap:6px;width:100%}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div{width:100%}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]{display:flex;width:100%;margin:0;padding:10px 14px;border-radius:12px;
  background:#ffffff;border:1px solid #e3e8ef;transition:background .15s ease,border-color .15s ease,box-shadow .15s ease;cursor:pointer}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover{border-color:#257de0;background:#eef5fe}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"],
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked){background:#257de0;border-color:#257de0;
  box-shadow:0 3px 10px rgba(37,125,224,.28)}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p,
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p{color:#ffffff;font-weight:600}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]){display:none}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p{font-size:.95rem}
.chan-trang{margin-top:18px;padding:12px 14px;border-radius:12px;background:#ffffff;border:1px solid #e3e8ef;font-size:.8rem;color:#5b6b7f;line-height:1.55}
.chan-trang b{color:#1f2a37}
/* ---- đầu trang + dải trạng thái ---- */
.dau-trang{margin:0 0 14px}
.dau-trang .tieu-de{font-size:1.7rem;font-weight:700;color:#1f2a37;margin:0}
.dau-trang .mo-ta{color:#5b6b7f;margin:2px 0 0;font-size:.95rem}
.dai-trang-thai{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:2px 0 14px}
.chip{display:inline-block;padding:4px 12px;border-radius:999px;font-size:.82rem;background:#eef5fe;color:#1757ac;border:1px solid #d3e4fb}
.chip.loc{background:#fff4ec;color:#9a4a16;border-color:#fbdcc6}
.chip.goi-y{background:transparent;border:none;color:#7a8799;padding-left:4px}
.tieu-de-the{font-weight:700;font-size:1rem;color:#1f2a37;margin-bottom:2px}
/* ---- thẻ KPI ---- */
[data-testid="stMetric"]{background:#ffffff;border:1px solid #e3e8ef;border-left:4px solid #257de0;border-radius:12px;
  padding:12px 16px;box-shadow:0 1px 3px rgba(16,24,40,.06)}
h3{font-size:1.12rem !important}
</style>"""


def tieu_de_trang(trang, mo_ta):
    st.markdown(f'<div class="dau-trang"><p class="tieu-de">{trang}</p><p class="mo-ta">{mo_ta}</p></div>', unsafe_allow_html=True)


def dai_trang_thai(ten_nguon, tong, nguong, dung_val, dang_loc, so_loc, goi_y, chi_nguong=False):
    chips = [] if chi_nguong else [f'<span class="chip">📁 {html.escape(ten_nguon)} · {tong:,} hồ sơ</span>']
    chips.append(f'<span class="chip">🎚️ Ngưỡng {nguong:.3f} ({"F2 trên val" if dung_val else "tự chọn"})</span>')
    if chi_nguong:
        pass
    elif dang_loc:
        chips += [f'<span class="chip loc">🔎 {html.escape(x)}</span>' for x in dang_loc]
        chips.append(f'<span class="chip loc">→ còn {so_loc:,} hồ sơ</span>')
    else:
        chips.append('<span class="chip">🔎 Không lọc: hiển thị toàn bộ</span>')
    if goi_y:
        chips.append('<span class="chip goi-y">Thay đổi ở 📊 Tổng quan số liệu</span>')
    st.markdown(f'<div class="dai-trang-thai">{"".join(chips)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- khởi tạo
st.set_page_config(page_title="Stroke Risk Prediction - Dashboard", page_icon="🧠", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
model, bo, info, _, _ = nap_mo_hinh()
NGUONG_VAL = float(info["nguong_f2_val"])

TRANG = ["📊 Tổng quan số liệu", "🎯 Hiệu năng mô hình", "📋 Danh sách ưu tiên", "🔍 Giải thích hồ sơ bệnh nhân",
         "✍️ Dự đoán hồ sơ mới", "ℹ️ Thông tin mô hình"]
MO_TA_TRANG = dict(zip(TRANG, [
    "",
    "",
    "",
    "",
    "",
    "",
]))
# Ba lựa chọn nguồn dữ liệu trên giao diện:
#   NGUON[0] = trường hợp 1 (NHANES) · NGUON[1] = trường hợp 2 (BRFSS test.csv) · NGUON[2] = tệp CSV tự tải lên
NGUON = ["NHANES 2017–2023", "Tập kiểm thử BRFSS (test.csv)", "Tải tệp CSV"]
TEN_NHANES = "NHANES 2017–2023"
if DU_LIEU_MAC_DINH not in ("NHANES", "BRFSS"):
    raise ValueError(f'DU_LIEU_MAC_DINH phải là "NHANES" hoặc "BRFSS", đang là {DU_LIEU_MAC_DINH!r}')
NGUON_MAC_DINH = NGUON[0] if DU_LIEU_MAC_DINH == "NHANES" else NGUON[1]
TEN_MAC_DINH = TEN_NHANES if DU_LIEU_MAC_DINH == "NHANES" else "test.csv"


@st.cache_data(show_spinner="Đang chuyển NHANES 2017–2023 sang lược đồ BRFSS…")
def du_lieu_nhanes():
    """CSV (bytes) của NHANES decoded đã chuyển sang 17 cột BRFSS, cùng các cột đã điền bằng mode của train."""
    out, mode = chuyen_nhanes.tao_du_lieu()
    return out.to_csv(index=False).encode("utf-8"), mode


BO_LOC = [  # (khóa session_state, nhãn, cột, lựa chọn, cách hiển thị)
    ("loc_gioi", "Giới tính", "sex", CAT_DOMAIN["sex"], vi),
    ("loc_tuoi", "Nhóm tuổi", "nhom_tuoi", NHAN_TUOI, str),
    ("loc_suc_khoe", "Sức khỏe tự đánh giá", "general_health", CAT_DOMAIN["general_health"], vi),
    ("loc_huyet_ap", "Tăng huyết áp", "high_bp", CAT_DOMAIN["high_bp"], vi),
    ("loc_hut", "Hút thuốc", "smoking_status", CAT_DOMAIN["smoking_status"], vi),
    ("loc_tieu_duong", "Đái tháo đường", "diabetes", CAT_DOMAIN["diabetes"], vi),
    ("loc_muc", "Mức nguy cơ", "muc_nguy_co", MUC, str),
]
ss = st.session_state
MAC_DINH = {"trang": TRANG[0], "nguon": NGUON_MAC_DINH, "dung_nguong_val": True, "nguong_tu_chon": NGUONG_VAL,
            **{k: [] for k, *_ in BO_LOC}}
for k, gt in MAC_DINH.items():
    # Widget của trang Tổng quan không được vẽ khi đang ở trang khác; gán lại để Streamlit không xóa giá trị.
    ss[k] = ss[k] if k in ss else gt


def xoa_bo_loc():
    for k, *_ in BO_LOC:
        ss[k] = []


def nhan_tep():
    f = ss.get("tep_csv")
    if f is not None:
        ss["du_lieu_tai"] = (f.getvalue(), f.name)
    else:
        ss.pop("du_lieu_tai", None)


def bo_tep():
    ss.pop("du_lieu_tai", None)


with st.sidebar:
    st.markdown('<div class="thuong-hieu"><span class="bieu-tuong">🧠</span><div><div class="ten">Stroke Risk Prediction</div>'
                '<div class="phu">Dự báo nguy cơ đột quỵ · Nhóm 9</div></div></div><div class="nhan-menu">Điều hướng</div>',
                unsafe_allow_html=True)
    trang = st.radio("Điều hướng", TRANG, key="trang", label_visibility="collapsed")
    st.markdown(f'<div class="chan-trang"><b>Mô hình</b><br>{TEN_PHUONG_AN}<br><b>Ngưỡng mặc định</b><br>'
                f'{NGUONG_VAL:.4f} (tối ưu F2 trên val)</div>', unsafe_allow_html=True)

tieu_de_trang(trang, MO_TA_TRANG[trang])

# ---------------------------------------------------------------- thẻ cấu hình (chỉ vẽ ở trang Tổng quan)
if trang == TRANG[0]:
    with st.container(border=True):
        st.markdown('<div class="tieu-de-the">⚙️ Cấu hình</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            st.radio("Dữ liệu đầu vào (Input)", NGUON, key="nguon", horizontal=True)
            if ss["nguon"] == NGUON[0]:
                st.caption("NHANES không có 8 cột (nghề nghiệp, vận động, cholesterol, hen, thận, sức khỏe tự đánh giá, "
                           "số ngày sức khỏe thể chất/tinh thần kém): điền bằng giá trị phổ biến nhất của train BRFSS. "
                           "Tăng huyết áp tính từ huyết áp đo ≥ 140/90.")
            if ss["nguon"] == NGUON[2]:
                st.file_uploader("Tệp CSV hồ sơ", type="csv", key="tep_csv", on_change=nhan_tep, label_visibility="collapsed",
                                 help=f"Cần đủ {len(FEATURES)} cột: {', '.join(FEATURES)}. Có thêm cột '{TARGET}' (0/1) thì xem được hiệu năng.")
                u1, u2 = st.columns([3, 2])
                if "du_lieu_tai" in ss:
                    u1.caption(f"Đang dùng tệp **{ss['du_lieu_tai'][1]}**.")
                    u2.button(f"Bỏ tệp, dùng {TEN_MAC_DINH}", on_click=bo_tep, width="stretch")
                else:
                    u1.caption(f"Chưa có tệp: đang dùng {TEN_MAC_DINH}.")
                    u2.download_button("Tải tệp mẫu", pd.read_csv(TEST_PATH, nrows=20).drop(columns=TARGET).to_csv(index=False).encode("utf-8-sig"),
                                       file_name="mau_ho_so.csv", mime="text/csv", width="stretch")
        with c2:
            st.toggle(f"Ngưỡng F2 trên val ({NGUONG_VAL:.3f})", key="dung_nguong_val",
                      help="Ngưỡng tối ưu F2 trên tập val, dùng trong báo cáo. Tắt để tự chọn ngưỡng.")
            if ss["dung_nguong_val"]:
                st.caption("Bật/Tắt để có thể tự nhập ngưỡng cảnh báo.")
            else:
                st.number_input("Ngưỡng cảnh báo (0.010 – 0.990)", min_value=0.01, max_value=0.99, step=0.001, format="%.3f",
                                key="nguong_tu_chon", help="Xác suất ≥ ngưỡng thì cảnh báo nguy cơ cao. Ngưỡng thấp: bắt thêm ca, "
                                                         "nhưng cảnh báo nhầm nhiều hơn.")
        so_bo_loc = sum(bool(ss[k]) for k, *_ in BO_LOC)
        with st.expander(f"🔎 Bộ lọc hồ sơ{f' ({so_bo_loc} đang áp dụng)' if so_bo_loc else ''}", key="mo_bo_loc"):
            cot_loc = st.columns(4)
            for i, (k, nhan, _, lua_chon, hien) in enumerate(BO_LOC):
                with cot_loc[i % 4]:
                    st.multiselect(nhan, lua_chon, key=k, format_func=hien, placeholder="Tất cả")
            with cot_loc[3]:
                st.button("✖ Xóa bộ lọc", on_click=xoa_bo_loc, disabled=so_bo_loc == 0, width="stretch")
            st.caption("")

# ---------------------------------------------------------------- dữ liệu, ngưỡng, bộ lọc (dùng chung mọi trang)
nguon = ss["nguon"]
if nguon == NGUON[2] and "du_lieu_tai" not in ss:
    nguon = NGUON_MAC_DINH  # chọn "Tải tệp CSV" mà chưa có tệp → dùng dữ liệu mặc định (DU_LIEU_MAC_DINH)

if nguon == NGUON[2]:
    # Tệp CSV người dùng tự tải lên
    du_lieu, ten_nguon = ss["du_lieu_tai"]
elif nguon == NGUON[1]:
    # Trường hợp 2: tập kiểm thử BRFSS 2023 (test.csv)
    du_lieu, ten_nguon = TEST_PATH.read_bytes(), "test.csv"
else:
    # Trường hợp 1: NHANES 2017–2023, chuyển sang lược đồ BRFSS bằng dashboard/chuyen_nhanes.py
    try:
        du_lieu, _ = du_lieu_nhanes()
    except (OSError, ValueError) as e:
        st.error(f"Không đọc được {TEN_NHANES} ({chuyen_nhanes.NGUON.relative_to(ROOT).as_posix()}): {e}")
        st.stop()
    ten_nguon = TEN_NHANES
df, shap, loi = xu_ly(du_lieu, ten_nguon)
if loi:
    st.error(f"Tệp **{ten_nguon}** không đúng lược đồ huấn luyện:\n\n" + "\n".join(f"- {x}" for x in loi)
             + "\n\nĐổi tệp hoặc chọn lại nguồn dữ liệu ở 📊 Tổng quan số liệu.")
    st.stop()
la_test = ten_nguon == "test.csv"
co_nhan = TARGET in df.columns
dung_nguong_val = bool(ss["dung_nguong_val"])
nguong = NGUONG_VAL if dung_nguong_val else float(ss["nguong_tu_chon"])

df["muc_nguy_co"] = gan_muc(df["xac_suat"].to_numpy(), nguong)
df["canh_bao"] = df["xac_suat"] >= nguong
mask = np.ones(len(df), dtype=bool)
dang_loc = []
for k, nhan, cot, _, hien in BO_LOC:
    if ss[k]:  # ô trống = không lọc theo tiêu chí này
        mask &= df[cot].astype(str).isin([str(x) for x in ss[k]]).to_numpy()
        dang_loc.append(f"{nhan}: {', '.join(hien(x) for x in ss[k])}")
loc, shap_loc = df[mask].copy(), shap[mask]

if trang != TRANG[5]:
    dai_trang_thai(ten_nguon, len(df), nguong, dung_nguong_val, dang_loc, len(loc),
                   goi_y=trang != TRANG[0], chi_nguong=trang == TRANG[4])

if trang in TRANG[:4] and loc.empty:
    st.warning("Không có hồ sơ nào khớp bộ lọc. Hãy nới bộ lọc ở 📊 Tổng quan số liệu.")

# ---------------------------------------------------------------- trang 1: tổng quan
elif trang == TRANG[0]:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Số hồ sơ bệnh nhân",f"{len(loc):,}")
    k2.metric("Cảnh báo nguy cơ cao", f"{int(loc['canh_bao'].sum()):,}", f"{loc['canh_bao'].mean():.1%} số hồ sơ", delta_color="off")
    k3.metric("Xác suất nguy cơ TB", f"{loc['xac_suat'].mean():.3f}")
    k4.metric("Số bệnh nền TB", f"{loc['so_benh_nen'].mean():.2f}")
    k5.metric("Tuổi trung bình", f"{loc['age'].mean():.1f}")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.subheader("Phân bố mức nguy cơ")
        d = loc["muc_nguy_co"].value_counts().reindex(MUC, fill_value=0).rename_axis("muc").reset_index(name="so_ho_so")
        d["ty_le"] = d["so_ho_so"] / d["so_ho_so"].sum()
        cot = alt.Chart(d).mark_bar(cornerRadiusEnd=4, size=26).encode(
            x=alt.X("so_ho_so:Q", title="Số hồ sơ"), y=alt.Y("muc:N", title=None, sort=MUC),
            color=alt.Color("muc:N", scale=alt.Scale(domain=MUC, range=MAU_MUC), legend=None),
            tooltip=[alt.Tooltip("muc:N", title="Mức"), alt.Tooltip("so_ho_so:Q", title="Số hồ sơ", format=","), alt.Tooltip("ty_le:Q", title="Tỉ lệ", format=".1%")])
        st.altair_chart((cot + cot.mark_text(align="left", dx=4).encode(text=alt.Text("ty_le:Q", format=".1%"), color=alt.value("#666666"))).properties(height=200), width="stretch")
        st.caption(f"Cao: xác suất ≥ {nguong:.3f} · Trung bình: {min(0.5, nguong):.3f} – {nguong:.3f} · Thấp: < {min(0.5, nguong):.3f}")
    with c2, st.container(border=True):
        st.subheader("Phân bố xác suất nguy cơ")
        hist = alt.Chart(loc[["xac_suat"]]).mark_bar(color=XANH, cornerRadiusEnd=2).encode(
            x=alt.X("xac_suat:Q", bin=alt.Bin(step=0.025), title="Xác suất đột quỵ dự báo"), y=alt.Y("count():Q", title="Số hồ sơ"),
            tooltip=[alt.Tooltip("xac_suat:Q", bin=alt.Bin(step=0.025), title="Khoảng"), alt.Tooltip("count():Q", title="Số hồ sơ", format=",")])
        st.altair_chart((hist + duong_tham_chieu(nguong, "x", "Ngưỡng cảnh báo", ".3f")).properties(height=230), width="stretch")
    c3, c4 = st.columns(2)
    with c3, st.container(border=True):
        st.subheader("Tỉ lệ cảnh báo theo nhóm tuổi")
        d = loc.groupby("nhom_tuoi", observed=True).agg(ty_le=("canh_bao", "mean"), so_ho_so=("canh_bao", "size")).reset_index()
        st.altair_chart(alt.Chart(d).mark_bar(cornerRadiusEnd=4, color=XANH, size=30).encode(
            x=alt.X("nhom_tuoi:N", title="Nhóm tuổi", sort=NHAN_TUOI, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("ty_le:Q", title="Tỉ lệ cảnh báo", axis=alt.Axis(format=".0%")),
            tooltip=[alt.Tooltip("nhom_tuoi:N", title="Nhóm tuổi"), alt.Tooltip("ty_le:Q", title="Tỉ lệ cảnh báo", format=".1%"), alt.Tooltip("so_ho_so:Q", title="Số hồ sơ", format=",")]
        ).properties(height=270), width="stretch")
    with c4, st.container(border=True):
        st.subheader("Yếu tố ảnh hưởng nhiều nhất")
        d = pd.DataFrame({"mo_ta": [TEN_YEU_TO[k] for k in shap_loc.columns], "dong_gop": shap_loc.abs().mean().to_numpy()})
        st.altair_chart(alt.Chart(d.nlargest(10, "dong_gop")).mark_bar(cornerRadiusEnd=4, color=XANH, size=16).encode(
            x=alt.X("dong_gop:Q", title="Mức ảnh hưởng trung bình |SHAP|"), y=alt.Y("mo_ta:N", title=None, sort="-x"),
            tooltip=[alt.Tooltip("mo_ta:N", title="Yếu tố"), alt.Tooltip("dong_gop:Q", title="|SHAP| TB", format=".3f")]
        ).properties(height=270), width="stretch")
    with st.container(border=True):
        st.subheader("Xác suất nguy cơ trung bình: nhóm tuổi × sức khỏe tự đánh giá")
        d = loc.groupby(["nhom_tuoi", "general_health"], observed=True).agg(xs=("xac_suat", "mean"), n=("xac_suat", "size")).reset_index()
        d["suc_khoe"] = d["general_health"].map(vi)
        nhiet = alt.Chart(d).mark_rect(stroke="white", strokeWidth=2, cornerRadius=3).encode(
            x=alt.X("suc_khoe:N", title="Sức khỏe tự đánh giá", sort=[vi(v) for v in CAT_DOMAIN["general_health"]], axis=alt.Axis(labelAngle=0)),
            y=alt.Y("nhom_tuoi:N", title="Nhóm tuổi", sort=NHAN_TUOI),
            color=alt.Color("xs:Q", title="Xác suất TB", scale=alt.Scale(range=["#cce3fd", "#0e3d7e"])),
            tooltip=[alt.Tooltip("nhom_tuoi:N", title="Nhóm tuổi"), alt.Tooltip("suc_khoe:N", title="Sức khỏe"), alt.Tooltip("xs:Q", title="Xác suất TB", format=".3f"), alt.Tooltip("n:Q", title="Số hồ sơ", format=",")])
        so = nhiet.mark_text(fontSize=12).encode(text=alt.Text("xs:Q", format=".2f"), color=alt.condition(alt.datum.xs > 0.55, alt.value("white"), alt.value("#191919")))
        st.altair_chart((nhiet + so).properties(height=260), width="stretch")

# ---------------------------------------------------------------- trang 2: hiệu năng
elif trang == TRANG[1]:
    if not co_nhan:
        st.info(f"Dữ liệu này không có cột nhãn '{TARGET}' nên chưa đối chiếu được hiệu năng.")
    else:
        if la_test:
            with st.container(border=True):
                st.subheader("Độ đo trên tập kiểm thử (đối chiếu với báo cáo)")
                y_all, p_all = df[TARGET].to_numpy(), df["xac_suat"].to_numpy()
                bao_cao = json.loads(KQ_BAO_CAO.read_text(encoding="utf-8"))["test"]
                xh = do_xep_hang(y_all, p_all)
                hang = []
                for ten, ng in [(f"Ngưỡng F2 val ({NGUONG_VAL:.4f})", NGUONG_VAL), ("Ngưỡng 0.5", 0.5)]:
                    m = do_tai_nguong(y_all, p_all, ng)
                    hang.append({"Ngưỡng": ten, "PR-AUC": xh["PR_AUC"], "ROC-AUC": xh["ROC_AUC"], "Recall": m["Recall"], "Precision": m["Precision"],
                                 "Specificity": m["Specificity"], "F2": m["F2"], "F1 macro": m["F1_macro"], "Accuracy": m["Accuracy"],
                                 "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"]})
                bang = pd.DataFrame(hang)
                khop = (abs(xh["PR_AUC"] - bao_cao["PR_AUC"]) < 1e-9 and abs(hang[0]["Recall"] - bao_cao["nguong_val"]["Recall"]) < 1e-9
                        and hang[0]["TP"] == bao_cao["nguong_val"]["TP"] and hang[0]["FP"] == bao_cao["nguong_val"]["FP"])
                st.dataframe(bang.style.format({c: "{:.4f}" for c in bang.columns[1:9]} | {c: "{:,}" for c in ["TP", "FP", "FN", "TN"]}), hide_index=True, width="stretch")
                (st.success if khop else st.error)(
                    ("✔ Khớp" if khop else "✘ Không khớp") + f" với kết quả báo cáo ({KQ_BAO_CAO.relative_to(ROOT).as_posix()}). "
                    f"Số liệu do mô hình tính lại trên toàn bộ {len(df):,} hồ sơ test, không phụ thuộc bộ lọc.")
        y = loc[TARGET].to_numpy()
        if y.sum() == 0 or y.sum() == len(y):
            st.info("Nhóm đang lọc chỉ có một lớp nên không vẽ được đường đánh đổi.")
        else:
            st.subheader("Đánh đổi Precision – Recall theo ngưỡng (nhóm đang lọc)")
            m = do_tai_nguong(y, loc["xac_suat"].to_numpy(), nguong)
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Recall (bắt được ca đột quỵ)", f"{m['Recall']:.1%}")
            h2.metric("Precision (cảnh báo đúng)", f"{m['Precision']:.1%}")
            h3.metric("Specificity", f"{m['Specificity']:.1%}")
            h4.metric("F2", f"{m['F2']:.3f}")
            prec, rec, thr = precision_recall_curve(y, loc["xac_suat"].to_numpy())
            d = pd.DataFrame({"nguong": thr, "Precision": prec[:-1], "Recall": rec[:-1]})
            d["F2"] = 5 * d["Precision"] * d["Recall"] / np.maximum(4 * d["Precision"] + d["Recall"], 1e-12)
            d = d.iloc[np.unique(np.linspace(0, len(d) - 1, 400).astype(int))].melt("nguong", var_name="do_do", value_name="gia_tri")
            c1, c2 = st.columns([3, 2])
            with c1, st.container(border=True):
                st.markdown("**Precision, Recall, F2 theo ngưỡng**")
                duong = alt.Chart(d).mark_line(strokeWidth=2).encode(
                    x=alt.X("nguong:Q", title="Ngưỡng phân loại", scale=alt.Scale(domain=[0, 1])), y=alt.Y("gia_tri:Q", title="Giá trị", axis=alt.Axis(format=".0%")),
                    color=alt.Color("do_do:N", title=None, scale=alt.Scale(domain=["Recall", "Precision", "F2"], range=[DO, XANH, "#7b52c7"]), legend=alt.Legend(orient="bottom")),
                    tooltip=[alt.Tooltip("nguong:Q", title="Ngưỡng", format=".3f"), alt.Tooltip("do_do:N", title="Độ đo"), alt.Tooltip("gia_tri:Q", title="Giá trị", format=".1%")])
                st.altair_chart((duong + duong_tham_chieu(nguong, "x", "Ngưỡng đang chọn", ".3f")).properties(height=300), width="stretch")
                st.caption("")
            with c2, st.container(border=True):
                st.markdown("**Ma trận nhầm lẫn tại ngưỡng đang chọn**")
                st.altair_chart(ma_tran_nham_lan(m), width="stretch")
                st.caption(f"Cứ {m['TP'] + m['FP']:,} cảnh báo thì {m['TP']:,} là ca đột quỵ thật; bỏ sót {m['FN']:,} ca.")

# ---------------------------------------------------------------- trang 3: danh sách ưu tiên
elif trang == TRANG[2]:
    st.caption("Danh sách sắp theo xác suất giảm dần; bấm tiêu đề cột để sắp xếp lại. Cột *Lý do chính* là các yếu tố làm tăng nguy cơ nhiều nhất "
               "của từng hồ sơ theo mô hình (SHAP).")
    so_dong = st.slider("Số hồ sơ nguy cơ cao nhất cần xem", 10, max(10, min(1000, len(loc))), min(100, max(10, len(loc))), 10)
    top = loc.nlargest(so_dong, "xac_suat").copy()
    top["hanh_dong"] = top["muc_nguy_co"].astype(str).map(HANH_DONG)
    for c in ["sex", "general_health", "high_bp", "diabetes", "smoking_status", "bmi_category"]:
        top[c] = top[c].map(vi)
    cot_hien = ["ma_ho_so", "xac_suat", "muc_nguy_co", "ly_do", "hanh_dong", "age", "sex", "general_health", "high_bp", "diabetes",
                "smoking_status", "bmi_category", "so_benh_nen"]
    # Tô màu theo mức nguy cơ, cùng bảng màu với biểu đồ "Phân bố mức nguy cơ" (MAU_MUC)
    mau = dict(zip(MUC, MAU_MUC))                       # màu đậm cho ô Mức nguy cơ
    nen = {"Cao": ("#fde3e3", "#b3292a"), "Trung bình": ("#fdebdf", "#b5561c"), "Thấp": ("#dff5e2", "#087a1c")}  # nền nhạt + chữ cho ô Xác suất
    muc_dong = top["muc_nguy_co"].astype(str)

    def to_xac_suat(cot):
        return [f"background-color: {nen[m][0]}; color: {nen[m][1]}; font-weight: 600" for m in muc_dong.loc[cot.index]]

    to_mau = (top[cot_hien].style
              .apply(to_xac_suat, subset=["xac_suat"])
              .map(lambda m: f"background-color: {mau[str(m)]}; color: white; font-weight: 600", subset=["muc_nguy_co"])
              .format({"xac_suat": "{:.3f}"}))
    st.dataframe(to_mau, hide_index=True, width="stretch", height=480, column_config={
        "ma_ho_so": st.column_config.NumberColumn("Mã hồ sơ", format="%d"),
        "xac_suat": st.column_config.NumberColumn("Xác suất"),
        "muc_nguy_co": "Mức nguy cơ", "ly_do": st.column_config.TextColumn("Lý do chính", width="large"),
        "hanh_dong": st.column_config.TextColumn("Đề xuất xử lý", width="medium"), "age": "Tuổi", "sex": "Giới tính",
        "general_health": "Sức khỏe", "high_bp": "Tăng HA", "diabetes": "Đái tháo đường", "smoking_status": "Hút thuốc",
        "bmi_category": "BMI", "so_benh_nen": "Số bệnh nền"})
    xuat = loc.sort_values("xac_suat", ascending=False).drop(columns=["canh_bao", TARGET], errors="ignore")
    xuat["hanh_dong"] = xuat["muc_nguy_co"].astype(str).map(HANH_DONG)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Tải toàn bộ hồ sơ đã lọc (CSV)", xuat.to_csv(index=False).encode("utf-8-sig"),
                       file_name="ho_so_nguy_co_dot_quy.csv", mime="text/csv", width="stretch")
    dem = loc["muc_nguy_co"].value_counts().reindex(MUC, fill_value=0)
    bao_cao_md = [f"# Báo cáo nguy cơ đột quỵ ({datetime.now():%d/%m/%Y %H:%M})", "",
                  f"- Mô hình: {TEN_PHUONG_AN}", f"- Nguồn dữ liệu: {ten_nguon}, {len(df):,} hồ sơ; sau lọc {len(loc):,} hồ sơ",
                  f"- Bộ lọc: {'; '.join(dang_loc) if dang_loc else 'không lọc'}",
                  f"- Ngưỡng cảnh báo: {nguong:.4f}" + (" (ngưỡng F2 chọn trên val)" if dung_nguong_val else " (tự chọn)"),
                  f"- Mức nguy cơ: Cao {dem['Cao']:,} · Trung bình {dem['Trung bình']:,} · Thấp {dem['Thấp']:,}"]
    if co_nhan and 0 < loc[TARGET].sum() < len(loc):
        m = do_tai_nguong(loc[TARGET].to_numpy(), loc["xac_suat"].to_numpy(), nguong)
        bao_cao_md.append(f"- Hiệu năng tại ngưỡng: Recall {m['Recall']:.1%}, Precision {m['Precision']:.1%}, F2 {m['F2']:.3f}")
    bao_cao_md += ["", "## Hồ sơ cần ưu tiên", "", "| Mã | Xác suất | Mức | Lý do chính |", "|---|---|---|---|"]
    bao_cao_md += [f"| {r.ma_ho_so} | {r.xac_suat:.3f} | {r.muc_nguy_co} | {r.ly_do} |" for r in loc.nlargest(min(50, len(loc)), "xac_suat").itertuples()]
    d2.download_button("📝 Tải báo cáo tóm tắt (Markdown)", "\n".join(bao_cao_md).encode("utf-8"), file_name="bao_cao_nguy_co_dot_quy.md",
                       mime="text/markdown", width="stretch")

# ---------------------------------------------------------------- trang 4: giải thích hồ sơ
elif trang == TRANG[3]:
    ds_ma = loc.sort_values("xac_suat", ascending=False)["ma_ho_so"].tolist()
    ma = st.selectbox("Chọn hồ sơ (sắp theo nguy cơ giảm dần)", ds_ma, format_func=lambda x: f"#{x} · xác suất {df.at[x - 1, 'xac_suat']:.3f}")
    r = df.loc[ma - 1]
    s = shap.loc[ma - 1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Xác suất đột quỵ", f"{r['xac_suat']:.3f}")
    c2.metric("Mức nguy cơ", str(r["muc_nguy_co"]))
    c3.metric("Tuổi", int(r["age"]))
    d = pd.DataFrame({"yeu_to": s.index, "dong_gop": s.to_numpy()})
    d["mo_ta"] = [mo_ta_yeu_to(k, r) for k in d["yeu_to"]]
    d = d.reindex(d["dong_gop"].abs().sort_values(ascending=False).index).head(10)
    with st.container(border=True):
        st.markdown("**10 yếu tố ảnh hưởng mạnh nhất đến dự đoán của hồ sơ này**")
        st.altair_chart(bieu_do_shap(d), width="stretch")
    tang = d[d["dong_gop"] > 0]["mo_ta"].tolist()[:4]
    giam = d[d["dong_gop"] < 0]["mo_ta"].tolist()[:3]
    so_sanh = "cao hơn" if r["xac_suat"] >= nguong else "thấp hơn"
    st.markdown(
        f"**Diễn giải:** Hồ sơ #{ma} có xác suất đột quỵ dự báo **{r['xac_suat']:.3f}**, {so_sanh} ngưỡng cảnh báo {nguong:.3f}, "
        f"nên xếp mức **{r['muc_nguy_co']}**.\n\n"
        f"- Yếu tố làm **tăng** nguy cơ: {', '.join(tang) if tang else 'không có yếu tố nổi bật'}.\n"
        f"- Yếu tố làm **giảm** nguy cơ: {', '.join(giam) if giam else 'không có yếu tố nổi bật'}.\n"
        f"- **Đề xuất:** {HANH_DONG[str(r['muc_nguy_co'])]}")
    st.caption("SHAP đo mỗi yếu tố đẩy dự đoán của mô hình lên hay xuống so với mức trung bình; đây là giải thích mô hình, không phải quan hệ nhân quả.")

# ---------------------------------------------------------------- trang 5: nhập tay
elif trang == TRANG[4]:
    st.caption("Dữ liệu nhập đi qua đúng bước tiền xử lý enriched như lúc huấn luyện rồi vào mô hình CatBoost.")
    with st.form("nhap_tay", border=True):
        c1, c2, c3 = st.columns(3, gap="large")
        v = {}
        with c1:
            st.markdown("**Thông tin chung**")
            v["age"] = st.number_input("Tuổi", *NUM_RANGE["age"], 60)
            v["sex"] = st.selectbox("Giới tính", CAT_DOMAIN["sex"], format_func=vi)
            v["employment"] = st.selectbox("Nghề nghiệp", CAT_DOMAIN["employment"], format_func=vi)
            v["bmi_category"] = st.selectbox("Phân loại BMI", CAT_DOMAIN["bmi_category"], index=2, format_func=vi)
            v["smoking_status"] = st.selectbox("Hút thuốc", CAT_DOMAIN["smoking_status"], format_func=vi)
        with c2:
            st.markdown("**Sức khỏe**")
            v["general_health"] = st.selectbox("Sức khỏe tự đánh giá", CAT_DOMAIN["general_health"], index=2, format_func=vi)
            v["diabetes"] = st.selectbox("Đái tháo đường", CAT_DOMAIN["diabetes"], format_func=vi)
            lo, hi = NUM_RANGE["physical_health_days"]
            v["physical_health_days"] = st.number_input(f"Số ngày sức khỏe thể chất kém ({lo}–{hi})", min_value=lo, max_value=hi, value=0, step=1,
                                                        help="Trong 30 ngày qua, bao nhiêu ngày sức khỏe thể chất không tốt")
            lo, hi = NUM_RANGE["mental_health_days"]
            v["mental_health_days"] = st.number_input(f"Số ngày sức khỏe tinh thần kém ({lo}–{hi})", min_value=lo, max_value=hi, value=0, step=1,
                                                      help="Trong 30 ngày qua, bao nhiêu ngày sức khỏe tinh thần không tốt")
        with c3:
            st.markdown("**Tiền sử bệnh & lối sống**")
            for c in BINARY_COLS:
                v[c] = "Yes" if st.checkbox(TEN_COT[c], value=(c == "physical_activity")) else "No"
        gui = st.form_submit_button("Dự đoán", type="primary")
    if gui:
        mot, loi1 = chuan_hoa_dau_vao(pd.DataFrame([v])[FEATURES])
        if loi1:
            st.error("; ".join(loi1))
        else:
            p1, s1 = du_doan(mot)
            them = tao_dac_trung(mot[FEATURES])
            r1 = mot.iloc[0].copy()
            r1["so_benh_nen"], r1["loi_song"] = int(them["comorbidity_count"].iloc[0]), int(them["lifestyle_risk_score"].iloc[0])
            muc1 = str(gan_muc(p1, nguong)[0])
            c1, c2 = st.columns(2)
            c1.metric("Xác suất đột quỵ", f"{p1[0]:.3f}")
            c2.metric("Mức nguy cơ", muc1, f"ngưỡng {nguong:.3f}", delta_color="off")
            d = pd.DataFrame({"yeu_to": s1.columns, "dong_gop": s1.iloc[0].to_numpy()})
            d["mo_ta"] = [mo_ta_yeu_to(k, r1) for k in d["yeu_to"]]
            d = d.reindex(d["dong_gop"].abs().sort_values(ascending=False).index).head(10)
            with st.container(border=True):
                st.altair_chart(bieu_do_shap(d), width="stretch")
            tang = d[d["dong_gop"] > 0]["mo_ta"].tolist()[:4]
            st.markdown(f"**Yếu tố làm tăng nguy cơ:** {', '.join(tang) if tang else 'không có yếu tố nổi bật'}.  \n**Đề xuất:** {HANH_DONG[muc1]}")

# ---------------------------------------------------------------- trang 6: về mô hình
elif trang == TRANG[5]:
    ts = info["tham_so"]
    with st.container(border=True):
        st.markdown(
            f"**Phương án:** {TEN_PHUONG_AN}  \n"
            f"**Tham số CatBoost** (dò trên 3 fold, lấy từ catboost_params.json): learning_rate = {ts['learning_rate']}, depth = {ts['depth']}, "
            f"l2_leaf_reg = {ts['l2_leaf_reg']}, iterations = {ts['iterations']}, auto_class_weights = Balanced (cost-sensitive), seed = {info['seed']}  \n"
            f"**Dữ liệu huấn luyện:** {info['so_dong_train']:,} hồ sơ train_clean, tỉ lệ đột quỵ {info['ty_le_lop_1_train']:.2%}; "
            f"{len(info['ten_dac_trung'])} cột sau mã hóa (17 thuộc tính gốc + 8 đặc trưng nghiệp vụ enriched)  \n"
            f"**Ngưỡng cảnh báo mặc định:** {NGUONG_VAL:.4f} (tối ưu F2 trên tập val)  \n"
            f"**Đối chiếu:** mô hình lưu trong dashboard/model tái tạo đúng xác suất đã báo cáo (lệch tối đa {max(info['doi_chieu']['lech_toi_da'].values()):.1e})")
    if TONG_HOP_PATH.exists():
        st.subheader("So sánh với các phương án khác (v2)")
        th = pd.read_csv(TONG_HOP_PATH, encoding="utf-8-sig")
        th = th[(th["phien_ban"] == "v2") & (th["trang_thai"] == "ok")]
        th = th.sort_values("test_PR_AUC", ascending=False).head(10)
        bang = th[["feature_set", "ky_thuat", "mo_hinh", "cv_PR_AUC_mean", "val_PR_AUC", "test_PR_AUC", "test_ROC_AUC", "test_Recall_ngval",
                   "test_Precision_ngval", "test_F2_ngval"]].rename(columns={
            "feature_set": "Đặc trưng", "ky_thuat": "Kỹ thuật", "mo_hinh": "Mô hình", "cv_PR_AUC_mean": "PR-AUC CV", "val_PR_AUC": "PR-AUC val",
            "test_PR_AUC": "PR-AUC test", "test_ROC_AUC": "ROC-AUC test", "test_Recall_ngval": "Recall test", "test_Precision_ngval": "Precision test",
            "test_F2_ngval": "F2 test"})
        bang.insert(0, "Chọn", np.where((bang["Kỹ thuật"] == "Cost-sensitive") & (bang["Mô hình"] == "CatBoost") & (bang["Đặc trưng"] == "enriched"), "★", ""))
        st.dataframe(bang.style.format({c: "{:.4f}" for c in bang.columns[4:]}), hide_index=True, width="stretch")
        st.caption("Top 10 phương án v2 theo PR-AUC test (results/balancing_v2/summary/results.csv). Recall/Precision/F2 tại ngưỡng F2 chọn trên val.")

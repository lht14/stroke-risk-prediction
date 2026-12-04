"""Dashboard kiểu Power BI: theo dõi nguy cơ đột quỵ trên tập test (coi là dữ liệu tương lai) bằng phương án tốt nhất Cost-sensitive + Stacking.

Chạy từ thư mục gốc repo:  streamlit run dashboard/app.py
Xác suất lấy sẵn từ results/mo_hinh_can_bang/cost_sensitive/stacking.npz (cột test, cùng thứ tự dòng với test.csv); ngưỡng cảnh báo mặc định là ngưỡng F2 đã chọn trên val.
"""
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cau_hinh import CAT_DOMAIN, FEATURES, KY_THUAT, MO_HINH, OUT_DIR, TARGET, TEST_PATH  # noqa: E402
from dac_trung import AGE_BINS, BINARY_COLS, tao_dac_trung  # noqa: E402

TONG_HOP_PATH = ROOT / json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))["results"]["mo_hinh_tong_hop"]
KT, MH = "cost_sensitive", "stacking"  # phương án tốt nhất: PR-AUC CV cao nhất (0.1836) trong 29 cặp kỹ thuật × mô hình
NHAN_TUOI = [f"{a + 1}–{b}" for a, b in zip(AGE_BINS[:-1], AGE_BINS[1:])]
MUC = ["Cao", "Trung bình", "Thấp"]
MAU_MUC = ["#dc3c3d", "#f18a59", "#0aac23"]  # bảng màu trạng thái: critical / serious / good, luôn đi kèm nhãn chữ
XANH = "#257de0"
TEN_YEU_TO = {"high_bp": "Tăng huyết áp", "high_cholesterol": "Cholesterol cao", "heart_attack": "Từng nhồi máu cơ tim", "heart_disease": "Bệnh tim mạch vành", "kidney_disease": "Bệnh thận", "asthma": "Hen suyễn", "heavy_drinking": "Uống rượu nhiều", "physical_activity": "Có vận động thể lực", "diabetes": "Đái tháo đường", "hut_thuoc": "Đang hút thuốc", "beo_phi": "Béo phì"}


@st.cache_data
def nap_du_lieu():
    df = pd.read_csv(TEST_PATH)
    z = np.load(OUT_DIR / KT / f"{MH}.npz")
    if len(z["test"]) != len(df):
        raise ValueError(f"Số xác suất ({len(z['test'])}) khác số dòng test.csv ({len(df)})")
    kq = json.loads((OUT_DIR / KT / f"{MH}.json").read_text(encoding="utf-8"))
    df.insert(0, "ma_ho_so", np.arange(1, len(df) + 1))
    df["xac_suat"] = z["test"]
    df["nhom_tuoi"] = pd.Categorical(pd.cut(df["age"], bins=AGE_BINS, labels=NHAN_TUOI).astype(str), NHAN_TUOI, ordered=True)
    df["so_benh_nen"] = tao_dac_trung(df[FEATURES])["comorbidity_count"].to_numpy()
    df["hut_thuoc"] = np.where(df["smoking_status"].str.startswith("Current"), "Yes", "No")
    df["beo_phi"] = np.where(df["bmi_category"] == "Obese", "Yes", "No")
    tong_hop = pd.read_csv(TONG_HOP_PATH, encoding="utf-8-sig")
    return df, kq, tong_hop


def gan_muc(p, nguong):
    return pd.Categorical(np.select([p >= nguong, p >= min(0.5, nguong)], MUC[:2], MUC[2]), MUC, ordered=True)


def do_tai_nguong(y, du_doan):
    tp, fp, fn, tn = int((du_doan & y).sum()), int((du_doan & ~y).sum()), int((~du_doan & y).sum()), int((~du_doan & ~y).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f2 = 5 * precision * recall / max(4 * precision + recall, 1e-12)
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "Precision": precision, "Recall": recall, "Specificity": tn / max(tn + fp, 1), "F2": f2}


def bieu_do_cot_ngang(d, x, y, tieu_de_x, dinh_dang=".1%", mau=XANH, sap_xep="-x", tooltip=None):
    return alt.Chart(d).mark_bar(cornerRadiusEnd=4, color=mau, size=18).encode(x=alt.X(f"{x}:Q", title=tieu_de_x, axis=alt.Axis(format=dinh_dang, grid=True)), y=alt.Y(f"{y}:N", title=None, sort=sap_xep), tooltip=tooltip or [alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:Q", format=dinh_dang)])


def duong_tham_chieu(gia_tri, truc="x", nhan=""):
    d = pd.DataFrame({"v": [gia_tri], "nhan": [nhan]})
    return alt.Chart(d).mark_rule(strokeDash=[4, 4], color="#666666", strokeWidth=1.5).encode(**{truc: "v:Q"}, tooltip=[alt.Tooltip("nhan:N", title="Tham chiếu"), alt.Tooltip("v:Q", title="Giá trị", format=".1%")])


st.set_page_config(page_title="Stroke Risk BI", page_icon="🧠", layout="wide")
st.markdown("<style>[data-testid='stMetric']{background:var(--secondary-background-color);border-left:4px solid #257de0;border-radius:6px;padding:10px 14px}</style>", unsafe_allow_html=True)
df, kq, tong_hop = nap_du_lieu()
nguong_val = float(kq["test"]["nguong_val"]["nguong"])
co_nhan = TARGET in df.columns

# ---------------------------------------------------------------- bộ lọc (Filters pane)
with st.sidebar:
    st.header("Bộ lọc")
    dung_nguong_val = st.toggle("Dùng ngưỡng F2 chọn trên val", value=True, help=f"Ngưỡng {nguong_val:.4f} tối ưu F2 trên tập val (theo báo cáo)")
    nguong = nguong_val if dung_nguong_val else st.slider("Ngưỡng cảnh báo nguy cơ cao", 0.30, 0.95, round(nguong_val, 3), 0.005, format="%.3f")
    gioi = st.multiselect("Giới tính", CAT_DOMAIN["sex"], default=CAT_DOMAIN["sex"])
    tuoi = st.multiselect("Nhóm tuổi", NHAN_TUOI, default=NHAN_TUOI)
    suc_khoe = st.multiselect("Sức khỏe tự đánh giá", CAT_DOMAIN["general_health"], default=CAT_DOMAIN["general_health"])
    huyet_ap = st.multiselect("Tăng huyết áp", CAT_DOMAIN["high_bp"], default=CAT_DOMAIN["high_bp"])
    hut = st.multiselect("Hút thuốc", CAT_DOMAIN["smoking_status"], default=CAT_DOMAIN["smoking_status"])
    tieu_duong = st.multiselect("Đái tháo đường", CAT_DOMAIN["diabetes"], default=CAT_DOMAIN["diabetes"])
    muc_chon = st.multiselect("Mức nguy cơ", MUC, default=MUC)

df["muc_nguy_co"] = gan_muc(df["xac_suat"].to_numpy(), nguong)
loc = df[df["sex"].isin(gioi) & df["nhom_tuoi"].isin(tuoi) & df["general_health"].isin(suc_khoe) & df["high_bp"].isin(huyet_ap) & df["smoking_status"].isin(hut) & df["diabetes"].isin(tieu_duong) & df["muc_nguy_co"].isin(muc_chon)].copy()
loc["canh_bao"] = loc["xac_suat"] >= nguong

# ---------------------------------------------------------------- tiêu đề + KPI
st.title("🧠 Dashboard nguy cơ đột quỵ – CDC BRFSS 2023")
st.caption(f"Phương án: **{KY_THUAT[KT]} + {MO_HINH[MH]}** · Dữ liệu tương lai: tập test {len(df):,} hồ sơ · Đang hiển thị **{len(loc):,}** hồ sơ sau lọc · Ngưỡng cảnh báo **{nguong:.3f}**")
if loc.empty:
    st.warning("Không có hồ sơ nào khớp bộ lọc. Hãy nới bộ lọc ở thanh bên trái.")
    st.stop()
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Số hồ sơ", f"{len(loc):,}")
k2.metric("Cảnh báo nguy cơ cao", f"{int(loc['canh_bao'].sum()):,}", f"{loc['canh_bao'].mean():.1%} số hồ sơ", delta_color="off")
k3.metric("Xác suất nguy cơ TB", f"{loc['xac_suat'].mean():.3f}")
k4.metric("Số bệnh nền TB", f"{loc['so_benh_nen'].mean():.2f}")
if co_nhan:
    k5.metric("Tỉ lệ đột quỵ thực tế", f"{loc[TARGET].mean():.2%}", f"{int(loc[TARGET].sum()):,} ca", delta_color="off")
else:
    k5.metric("Tuổi trung bình", f"{loc['age'].mean():.1f}")

tab1, tab2, tab3 = st.tabs(["📊 Tổng quan nguy cơ", "🎯 Hiệu năng mô hình", "📋 Danh sách ưu tiên"])

# ---------------------------------------------------------------- tab 1: tổng quan
with tab1:
    c1, c2 = st.columns(2)
    d_muc = loc["muc_nguy_co"].value_counts().reindex(MUC, fill_value=0).rename_axis("muc").reset_index(name="so_ho_so")
    d_muc["ty_le"] = d_muc["so_ho_so"] / d_muc["so_ho_so"].sum()
    with c1:
        st.subheader("Phân bố mức nguy cơ")
        cot = alt.Chart(d_muc).mark_bar(cornerRadiusEnd=4, size=26).encode(x=alt.X("so_ho_so:Q", title="Số hồ sơ"), y=alt.Y("muc:N", title=None, sort=MUC), color=alt.Color("muc:N", scale=alt.Scale(domain=MUC, range=MAU_MUC), legend=None), tooltip=[alt.Tooltip("muc:N", title="Mức"), alt.Tooltip("so_ho_so:Q", title="Số hồ sơ", format=","), alt.Tooltip("ty_le:Q", title="Tỉ lệ", format=".1%")])
        nhan = cot.mark_text(align="left", dx=4).encode(text=alt.Text("ty_le:Q", format=".1%"), color=alt.value("#666666"))
        st.altair_chart((cot + nhan).properties(height=200), width="stretch")
        st.caption(f"Cao: xác suất ≥ {nguong:.3f} · Trung bình: 0.5 – {nguong:.3f} · Thấp: < 0.5")
    with c2:
        st.subheader("Phân bố xác suất nguy cơ")
        d_hist = loc[["xac_suat"]]
        hist = alt.Chart(d_hist).mark_bar(color=XANH, cornerRadiusEnd=2).encode(x=alt.X("xac_suat:Q", bin=alt.Bin(step=0.025), title="Xác suất đột quỵ dự báo"), y=alt.Y("count():Q", title="Số hồ sơ"), tooltip=[alt.Tooltip("xac_suat:Q", bin=alt.Bin(step=0.025), title="Khoảng xác suất"), alt.Tooltip("count():Q", title="Số hồ sơ", format=",")])
        st.altair_chart((hist + duong_tham_chieu(nguong, "x", "Ngưỡng cảnh báo")).properties(height=230), width="stretch")
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Tỉ lệ cảnh báo theo nhóm tuổi")
        d_tuoi = loc.groupby("nhom_tuoi", observed=True).agg(ty_le_canh_bao=("canh_bao", "mean"), so_ho_so=("canh_bao", "size")).reset_index()
        bieu_do = alt.Chart(d_tuoi).mark_bar(cornerRadiusEnd=4, color=XANH, size=30).encode(x=alt.X("nhom_tuoi:N", title="Nhóm tuổi", sort=NHAN_TUOI, axis=alt.Axis(labelAngle=0)), y=alt.Y("ty_le_canh_bao:Q", title="Tỉ lệ cảnh báo", axis=alt.Axis(format=".0%")), tooltip=[alt.Tooltip("nhom_tuoi:N", title="Nhóm tuổi"), alt.Tooltip("ty_le_canh_bao:Q", title="Tỉ lệ cảnh báo", format=".1%"), alt.Tooltip("so_ho_so:Q", title="Số hồ sơ", format=",")])
        st.altair_chart(bieu_do.properties(height=260), width="stretch")
    with c4:
        st.subheader("Tỉ lệ cảnh báo khi có yếu tố nguy cơ")
        d_yt = pd.DataFrame([{"yeu_to": TEN_YEU_TO[c], "ty_le_canh_bao": loc.loc[loc[c] == "Yes", "canh_bao"].mean(), "so_ho_so": int((loc[c] == "Yes").sum())} for c in BINARY_COLS + ["diabetes", "hut_thuoc", "beo_phi"]]).dropna()
        tooltip = [alt.Tooltip("yeu_to:N", title="Yếu tố"), alt.Tooltip("ty_le_canh_bao:Q", title="Tỉ lệ cảnh báo", format=".1%"), alt.Tooltip("so_ho_so:Q", title="Số hồ sơ có yếu tố", format=",")]
        st.altair_chart((bieu_do_cot_ngang(d_yt, "ty_le_canh_bao", "yeu_to", "Tỉ lệ cảnh báo trong nhóm có yếu tố", tooltip=tooltip) + duong_tham_chieu(loc["canh_bao"].mean(), "x", "Tỉ lệ cảnh báo chung")).properties(height=300), width="stretch")
        st.caption("Đường nét đứt: tỉ lệ cảnh báo chung của nhóm đang lọc.")
    st.subheader("Xác suất nguy cơ trung bình: nhóm tuổi × sức khỏe tự đánh giá")
    d_nhiet = loc.groupby(["nhom_tuoi", "general_health"], observed=True).agg(xac_suat_tb=("xac_suat", "mean"), so_ho_so=("xac_suat", "size")).reset_index()
    nhiet = alt.Chart(d_nhiet).mark_rect(stroke="white", strokeWidth=2, cornerRadius=3).encode(x=alt.X("general_health:N", title="Sức khỏe tự đánh giá", sort=CAT_DOMAIN["general_health"], axis=alt.Axis(labelAngle=0)), y=alt.Y("nhom_tuoi:N", title="Nhóm tuổi", sort=NHAN_TUOI), color=alt.Color("xac_suat_tb:Q", title="Xác suất TB", scale=alt.Scale(range=["#cce3fd", "#0e3d7e"])), tooltip=[alt.Tooltip("nhom_tuoi:N", title="Nhóm tuổi"), alt.Tooltip("general_health:N", title="Sức khỏe"), alt.Tooltip("xac_suat_tb:Q", title="Xác suất TB", format=".3f"), alt.Tooltip("so_ho_so:Q", title="Số hồ sơ", format=",")])
    so = nhiet.mark_text(fontSize=12).encode(text=alt.Text("xac_suat_tb:Q", format=".2f"), color=alt.condition(alt.datum.xac_suat_tb > 0.55, alt.value("white"), alt.value("#191919")))
    st.altair_chart((nhiet + so).properties(height=260), width="stretch")

# ---------------------------------------------------------------- tab 2: hiệu năng mô hình
with tab2:
    if not co_nhan:
        st.info("Dữ liệu tương lai chưa có nhãn đột quỵ nên chưa đối chiếu được hiệu năng.")
    else:
        y = loc[TARGET].to_numpy().astype(bool)
        m = do_tai_nguong(y, loc["canh_bao"].to_numpy())
        st.caption("Đối chiếu dự báo với nhãn thực tế khi dữ liệu tương lai đã có kết quả theo dõi. Số liệu tính trên nhóm đang lọc, tại ngưỡng đang chọn.")
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Recall (bắt được ca đột quỵ)", f"{m['Recall']:.1%}")
        h2.metric("Precision (cảnh báo đúng)", f"{m['Precision']:.1%}")
        h3.metric("Specificity", f"{m['Specificity']:.1%}")
        h4.metric("F2", f"{m['F2']:.3f}")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Ma trận nhầm lẫn")
            d_mt = pd.DataFrame([{"thuc_te": "Đột quỵ", "du_bao": "Cảnh báo", "so": m["TP"], "loai": "TP"}, {"thuc_te": "Đột quỵ", "du_bao": "Không cảnh báo", "so": m["FN"], "loai": "FN"}, {"thuc_te": "Không đột quỵ", "du_bao": "Cảnh báo", "so": m["FP"], "loai": "FP"}, {"thuc_te": "Không đột quỵ", "du_bao": "Không cảnh báo", "so": m["TN"], "loai": "TN"}])
            o = alt.Chart(d_mt).mark_rect(stroke="white", strokeWidth=2, cornerRadius=4).encode(x=alt.X("du_bao:N", title="Dự báo", sort=["Cảnh báo", "Không cảnh báo"], axis=alt.Axis(labelAngle=0, orient="top")), y=alt.Y("thuc_te:N", title="Thực tế", sort=["Đột quỵ", "Không đột quỵ"]), color=alt.Color("so:Q", scale=alt.Scale(type="log", range=["#cce3fd", "#1757ac"]), legend=None), tooltip=[alt.Tooltip("loai:N", title="Ô"), alt.Tooltip("so:Q", title="Số hồ sơ", format=",")])
            chu = o.mark_text(fontSize=16, fontWeight="bold").encode(text=alt.Text("so:Q", format=","), color=alt.value("#191919"))
            st.altair_chart((o + chu).properties(height=240), width="stretch")
        with c2:
            st.subheader("Tỉ lệ đột quỵ thực tế theo thập phân vị nguy cơ")
            if len(loc) >= 10:
                d_dec = loc.assign(thap_phan_vi=pd.qcut(loc["xac_suat"].rank(method="first", ascending=False), 10, labels=[f"D{i}" for i in range(1, 11)])).groupby("thap_phan_vi", observed=True).agg(ty_le=(TARGET, "mean"), so_ca=(TARGET, "sum"), so_ho_so=(TARGET, "size")).reset_index()
                cot = alt.Chart(d_dec).mark_bar(cornerRadiusEnd=4, color=XANH, size=24).encode(x=alt.X("thap_phan_vi:N", title="Thập phân vị (D1 = 10% nguy cơ cao nhất)", sort=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("ty_le:Q", title="Tỉ lệ đột quỵ thực tế", axis=alt.Axis(format=".0%")), tooltip=[alt.Tooltip("thap_phan_vi:N", title="Thập phân vị"), alt.Tooltip("ty_le:Q", title="Tỉ lệ đột quỵ", format=".2%"), alt.Tooltip("so_ca:Q", title="Số ca", format=","), alt.Tooltip("so_ho_so:Q", title="Số hồ sơ", format=",")])
                st.altair_chart((cot + duong_tham_chieu(loc[TARGET].mean(), "y", "Tỉ lệ đột quỵ chung")).properties(height=240), width="stretch")
                st.caption(f"D1 có tỉ lệ đột quỵ gấp {d_dec['ty_le'].iloc[0] / max(loc[TARGET].mean(), 1e-12):.1f} lần mức chung (đường nét đứt).")
            else:
                st.info("Cần ít nhất 10 hồ sơ để chia thập phân vị.")
    st.subheader("Vì sao chọn phương án này")
    bang = tong_hop.dropna(subset=["cv_PR_AUC_mean"]).sort_values("cv_PR_AUC_mean", ascending=False).head(10)
    bang = bang[["ky_thuat", "mo_hinh", "cv_PR_AUC_mean", "val_PR_AUC", "val_F2_ngval", "test_PR_AUC", "test_ROC_AUC", "test_Recall_ngval", "test_Precision_ngval"]].rename(columns={"ky_thuat": "Kỹ thuật", "mo_hinh": "Mô hình", "cv_PR_AUC_mean": "PR-AUC CV", "val_PR_AUC": "PR-AUC val", "val_F2_ngval": "F2 val", "test_PR_AUC": "PR-AUC test", "test_ROC_AUC": "ROC-AUC test", "test_Recall_ngval": "Recall test", "test_Precision_ngval": "Precision test"})
    bang.insert(0, "Chọn", np.where((bang["Kỹ thuật"] == KY_THUAT[KT]) & (bang["Mô hình"] == MO_HINH[MH]), "★", ""))
    st.dataframe(bang.style.format({c: "{:.4f}" for c in bang.columns[3:]}), hide_index=True, width="stretch")
    st.caption("Top 10 trong 29 cặp kỹ thuật cân bằng × mô hình, xếp theo PR-AUC CV 5-fold trên train. Chỉ số test chỉ để tham khảo, không dùng để chọn phương án.")

# ---------------------------------------------------------------- tab 3: danh sách ưu tiên
with tab3:
    so_dong = st.slider("Số hồ sơ nguy cơ cao nhất cần xem", 10, min(1000, max(10, len(loc))), min(100, max(10, len(loc))), 10)
    cot_hien = ["ma_ho_so", "xac_suat", "muc_nguy_co", "age", "sex", "general_health", "high_bp", "high_cholesterol", "diabetes", "heart_disease", "heart_attack", "smoking_status", "bmi_category", "so_benh_nen"] + ([TARGET] if co_nhan else [])
    top = loc.nlargest(so_dong, "xac_suat")[cot_hien]
    st.dataframe(top, hide_index=True, width="stretch", height=480, column_config={"ma_ho_so": st.column_config.NumberColumn("Mã hồ sơ", format="%d"), "xac_suat": st.column_config.ProgressColumn("Xác suất", min_value=0.0, max_value=1.0, format="%.3f"), "muc_nguy_co": "Mức nguy cơ", "age": "Tuổi", "sex": "Giới tính", "general_health": "Sức khỏe", "high_bp": "Tăng HA", "high_cholesterol": "Cholesterol cao", "diabetes": "Đái tháo đường", "heart_disease": "Bệnh tim", "heart_attack": "Nhồi máu cơ tim", "smoking_status": "Hút thuốc", "bmi_category": "BMI", "so_benh_nen": "Số bệnh nền", TARGET: "Đột quỵ thực tế"})
    st.download_button("⬇️ Tải toàn bộ hồ sơ đã lọc (CSV)", loc.sort_values("xac_suat", ascending=False).to_csv(index=False).encode("utf-8-sig"), file_name="ho_so_nguy_co_dot_quy.csv", mime="text/csv")

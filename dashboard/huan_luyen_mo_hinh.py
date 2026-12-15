"""Huấn luyện lại và lưu mô hình tốt nhất của nhóm cho dashboard: CatBoost + Cost-sensitive + bộ đặc trưng enriched.

Chạy từ thư mục gốc repo:  python dashboard/huan_luyen_mo_hinh.py

Repo chỉ lưu xác suất dự đoán (results/balancing_v2/paper_models/cost_sensitive/catboost.npz), không lưu mô hình.
Script này dựng lại đúng lần huấn luyện "full" của src/chay.py:
  - dữ liệu: toàn bộ train_clean.csv theo thứ tự dòng của data/balanced/folds.csv (cost-sensitive không sinh mẫu);
  - bộ mã hóa enriched fit trên chính phần huấn luyện đó;
  - tham số: "tot_nhat" trong catboost_params.json; tao_mo_hinh/huan_luyen của src/mo_hinh.py
    (auto_class_weights="Balanced", random_seed=42), thread_count=16 như máy đã chạy kết quả báo cáo.
Sau đó so xác suất val/test với catboost.npz và tính lại độ đo; lệch quá 1e-6 thì dừng, không lưu.

Đầu ra (dashboard/model/):
  catboost_cost_sensitive_enriched.cbm   mô hình CatBoost
  bo_ma_hoa_enriched.joblib              bộ tạo đặc trưng + mã hóa enriched đã fit
  thong_tin_mo_hinh.json                 tham số, ngưỡng F2 trên val, tên đặc trưng, độ đo, kết quả đối chiếu
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cau_hinh import BALANCED_DIR, OUT_DIR_V2, SEED  # noqa: E402
from danh_gia import do_tai_nguong, do_xep_hang, nguong_toi_uu  # noqa: E402
from dac_trung import ma_hoa, nap_du_lieu, nap_train, tao_bo_ma_hoa  # noqa: E402
from kho_can_bang import Kho  # noqa: E402
from mo_hinh import huan_luyen, xac_suat  # noqa: E402
from tien_ich import phien_ban_thu_vien  # noqa: E402

KT, MH, FS = "cost_sensitive", "catboost", "enriched"
NGUON = OUT_DIR_V2 / "paper_models" / KT
MODEL_DIR = Path(__file__).resolve().parent / "model"
SAI_SO = 1e-6
# CatBoost cho kết quả khác nhau theo số luồng. Kết quả báo cáo chạy với n_jobs=-1 trên máy 16 luồng
# (run_config.json: so_luong = 16), nên cố định 16 luồng để tái tạo đúng mô hình đó trên mọi máy.
SO_LUONG = 16


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    kq_goc = json.loads((NGUON / f"{MH}.json").read_text(encoding="utf-8"))
    ts = json.loads((NGUON / f"{MH}_params.json").read_text(encoding="utf-8"))["tot_nhat"]
    z = np.load(NGUON / f"{MH}.npz")
    assert kq_goc["feature_set"] == FS and kq_goc["che_do"] == "cost", "catboost.json không phải cost-sensitive + enriched"
    print(f"Tham số (catboost_params.json): {ts}")

    kho = Kho(BALANCED_DIR)
    X_all, y_all = nap_train()
    rid = kho.folds["row_id"].to_numpy()
    X_tr, y_tr = X_all.iloc[rid].reset_index(drop=True), y_all[rid]
    bo = tao_bo_ma_hoa(FS).fit(X_tr)
    X = ma_hoa(bo, X_tr)
    print(f"Train full: {len(y_tr):,} dòng, {X.shape[1]} cột, lớp 1 = {y_tr.mean():.2%}")

    t0 = time.time()
    model = huan_luyen(MH, ts, "cost", X, y_tr, n_jobs=SO_LUONG)
    print(f"Huấn luyện xong sau {time.time() - t0:.0f} giây")

    data = nap_du_lieu()
    p = {t: xac_suat(model, ma_hoa(bo, data[t][0])) for t in ("val", "test")}
    lech = {t: float(np.abs(p[t] - z[t]).max()) for t in ("val", "test")}
    print(f"Lệch tối đa so với catboost.npz: {lech}")
    if max(lech.values()) > SAI_SO:
        sys.exit(f"Xác suất lệch quá {SAI_SO} so với kết quả đã báo cáo; không lưu mô hình.")

    ng = nguong_toi_uu(data["val"][1], p["val"])
    do = {t: {**do_xep_hang(data[t][1], p[t]), "nguong_0.5": do_tai_nguong(data[t][1], p[t], 0.5),
              "nguong_val": do_tai_nguong(data[t][1], p[t], ng)} for t in ("val", "test")}
    for t in ("val", "test"):
        for k in ("PR_AUC", "ROC_AUC"):
            assert abs(do[t][k] - kq_goc[t][k]) < 1e-9, f"{t} {k} khác catboost.json"
    assert abs(ng - kq_goc["test"]["nguong_val"]["nguong"]) < 1e-9, "ngưỡng F2 khác catboost.json"

    MODEL_DIR.mkdir(exist_ok=True)
    model.save_model(str(MODEL_DIR / "catboost_cost_sensitive_enriched.cbm"))
    joblib.dump(bo, MODEL_DIR / "bo_ma_hoa_enriched.joblib")
    thong_tin = {
        "ky_thuat": KT, "mo_hinh": MH, "feature_set": FS, "seed": SEED, "tham_so": ts,
        "auto_class_weights": "Balanced", "thread_count": SO_LUONG, "nguong_f2_val": ng,
        "ten_dac_trung": list(bo.named_steps["ma_hoa"].get_feature_names_out()),
        "so_dong_train": int(len(y_tr)), "ty_le_lop_1_train": float(y_tr.mean()),
        "do_do": do, "cv_PR_AUC_mean": float(np.mean([c["PR_AUC"] for c in kq_goc["cv"]])),
        "doi_chieu": {"nguon": str((NGUON / f"{MH}.npz").relative_to(ROOT)).replace("\\", "/"),
                      "lech_toi_da": lech, "khop": True},
        "thu_vien": phien_ban_thu_vien(),
    }
    (MODEL_DIR / "thong_tin_mo_hinh.json").write_text(json.dumps(thong_tin, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    print(f"Đã lưu mô hình vào {MODEL_DIR}")
    print(f"Test: PR-AUC {do['test']['PR_AUC']:.4f} | ngưỡng F2 val {ng:.4f} → "
          f"Recall {do['test']['nguong_val']['Recall']:.4f}, Precision {do['test']['nguong_val']['Precision']:.4f}")


if __name__ == "__main__":
    main()

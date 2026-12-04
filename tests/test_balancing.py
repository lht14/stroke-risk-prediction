"""Kiểm thử các kỹ thuật cân bằng và hai giai đoạn xuất / đọc file.

    python -m pytest tests -q                  # toàn bộ (vài phút)
    python -m pytest tests -q -m "not slow"    # bỏ kiểm thử tương đương inline / file
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from can_bang import TUY_CHON_MAC_DINH, can_bang_tho, rose_r  # noqa: E402
from cau_hinh import (CO_TOMEK, ENRICHED_COLS, FEATURES, RATIO, SINH_MAU, TARGET, TEST_PATH,  # noqa: E402
                      VAL_PATH)
from dac_trung import (chon_mau, giai_ma_raw, kiem_tra_hop_le, ma_hoa, nap_du_lieu, nap_train,  # noqa: E402
                       tao_bo_ma_hoa, tao_dac_trung)
from kho_can_bang import kiem_tra_file, tao_folds, vi_tri_huan_luyen  # noqa: E402
from tien_ich import sha256_file  # noqa: E402

TC_NHANH = {**TUY_CHON_MAC_DINH, "ctgan_epochs": 2, "gan": {**TUY_CHON_MAC_DINH["gan"], "epochs": 3}}


@pytest.fixture(scope="module")
def mau():
    X, y = nap_train()
    rid = chon_mau(y, 3000)
    return X.iloc[rid].reset_index(drop=True), y[rid], rid


@pytest.fixture(scope="module")
def ket_qua(mau):
    """Chạy mỗi kỹ thuật sinh mẫu một lần trên mẫu 3.000 dòng (CTGAN/GAN ít epoch)."""
    X, y, rid = mau
    out = {}
    for kt in SINH_MAU:
        if kt in ("ctgan", "ctgan_smotenc_focal"):
            pytest.importorskip("ctgan")
        if kt == "gan":
            pytest.importorskip("torch")
        out[kt] = can_bang_tho(kt, X, y, rid, TC_NHANH)
    return out


def test_val_test_khong_doi(ket_qua):
    """Cân bằng không chạm vào val/test: file không đổi và nap_du_lieu trả về đúng nội dung file."""
    truoc = {p: sha256_file(p) for p in (VAL_PATH, TEST_PATH)}
    data = nap_du_lieu(2000)
    for ten, p in [("val", VAL_PATH), ("test", TEST_PATH)]:
        df = pd.read_csv(p)
        assert data[ten][0].equals(df[FEATURES])
        assert (data[ten][1] == df[TARGET].to_numpy()).all()
        assert sha256_file(p) == truoc[p]


@pytest.mark.parametrize("kt", SINH_MAU)
def test_mau_tong_hop_hop_le(ket_qua, kt):
    df = ket_qua[kt]
    assert kiem_tra_hop_le(df) == []
    tong_hop = df[df["is_synthetic"] == 1]
    assert len(tong_hop) > 0
    assert (tong_hop["row_id"] == -1).all()
    if kt not in ("rose_tomek", "ctgan_smotenc_focal"):  # ROSE (R) và CTGAN cả hai lớp sinh cả lớp 0
        assert (tong_hop[TARGET] == 1).all()


@pytest.mark.parametrize("kt", CO_TOMEK)
def test_tomek_chi_xoa_lop_0(ket_qua, kt):
    df = ket_qua[kt]
    for c in ("keep_raw", "keep_enriched"):
        assert (df.loc[df[TARGET] == 1, c] == 1).all(), f"{c}: Tomek xóa mẫu lớp 1"
        assert (df.loc[df[TARGET] == 0, c] == 0).any(), f"{c}: Tomek không xóa mẫu nào"


def test_rose_ty_le(mau, ket_qua):
    X, y, _ = mau
    for p in (0.5, 0.3):
        tc = {**TUY_CHON_MAC_DINH, "rose_p": p}
        out = rose_r(X, y, tc)
        N = len(out)
        assert N == len(y)  # mặc định ROSE(): N = kích thước train
        sai = 4 * np.sqrt(p * (1 - p) / N)  # 4 độ lệch chuẩn của tỉ lệ nhị thức
        assert abs(out[TARGET].mean() - p) < sai
    ov = ket_qua["rose_tomek_oversample"]
    assert (ov[TARGET] == 1).sum() == int(RATIO * (ov[TARGET] == 0).sum())


def test_focal_gradient_khop_sai_phan():
    torch = pytest.importorskip("torch")
    from mo_hinh_torch import focal_loss_logit
    g = torch.Generator().manual_seed(0)
    z0 = torch.randn(20, generator=g, dtype=torch.float64) * 3
    y = (torch.rand(20, generator=g) > 0.6).to(torch.float64)
    for alpha in (0.25, 0.5, 0.75):
        for gamma in (0, 1, 2, 3):
            z = z0.clone().requires_grad_(True)
            focal_loss_logit(z, y, alpha, gamma).backward()
            eps, so = 1e-6, torch.zeros_like(z0)
            for i in range(len(z0)):
                d = torch.zeros_like(z0)
                d[i] = eps
                so[i] = (focal_loss_logit(z0 + d, y, alpha, gamma) - focal_loss_logit(z0 - d, y, alpha, gamma)) / (2 * eps)
            assert torch.allclose(z.grad, so, atol=1e-7), (alpha, gamma)
    # γ = 0 là BCE có trọng số α_t
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z0, y, reduction="none")
    a_t = 0.25 * y + 0.75 * (1 - y)
    assert torch.allclose(focal_loss_logit(z0, y, 0.25, 0), (a_t * bce).mean())


def test_gan_x3_va_dung_chung_generator(mau, tmp_path):
    pytest.importorskip("torch")
    X, y, rid = mau
    n1 = int((y == 1).sum())
    cache = tmp_path / "g.pt"
    tc = {**TC_NHANH, "gan_cache": cache}
    a = can_bang_tho("gan", X, y, rid, tc)
    h = sha256_file(cache)
    b = can_bang_tho("gan_x3", X, y, rid, tc)
    assert sha256_file(cache) == h  # gan_x3 nạp lại generator của gan, không fit lại
    assert (b[TARGET] == 1).sum() == 3 * n1
    assert (a[TARGET] == 1).sum() == (a[TARGET] == 0).sum()


def test_cau_hinh_bai_1_co_dinh():
    from mo_hinh import danh_sach_cau_hinh
    for ten in ("mlp", "tabnet"):
        ds = danh_sach_cau_hinh(ten, "focal")
        assert len(ds) == 1 and ds[0]["alpha"] == 0.25 and ds[0]["gamma"] == 2.0
    m = danh_sach_cau_hinh("mlp", "focal")[0]
    assert m["hidden"] == [64] and m["dropout"] == 0.2 and m["batch_size"] == 32 and m["max_epochs"] == 50
    t = danh_sach_cau_hinh("tabnet", "focal")[0]
    assert (t["n_steps"], t["lambda_sparse"], t["virtual_batch_size"], t["batch_size"], t["lr"]) == (5, 1e-4, 128, 1024, 1e-3)


def test_mlp_ma_tran_baseline_bce_cung_kien_truc():
    from mo_hinh import danh_sach_cau_hinh
    bce = danh_sach_cau_hinh("mlp", None, bai_1=True)
    focal = danh_sach_cau_hinh("mlp", "focal")
    assert len(bce) == 1 and "alpha" not in bce[0] and "gamma" not in bce[0]
    assert {k: v for k, v in focal[0].items() if k not in ("alpha", "gamma")} == bce[0]


def test_kmeans_smote_thong_ke_cum(mau):
    X, y, rid = mau
    tk = {}
    df = can_bang_tho("kmeans_smote", X, y, rid, {**TC_NHANH, "thong_ke": tk})
    assert tk["so_cum"] == 8 and 1 <= tk["so_cum_chon"] <= 8  # 8 cụm: mặc định imblearn
    assert sum(c["n_sinh"] for c in tk["cum"]) == int(df["is_synthetic"].sum())
    assert all(c["ty_le_stroke"] >= tk["nguong"] for c in tk["cum"] if c["chon"])
    assert abs(tk["nguong"] - y.mean()) < 1e-6


def test_bo_dac_trung(mau):
    X, _, _ = mau
    raw = set(tao_bo_ma_hoa("raw").fit(X).named_steps["ma_hoa"].get_feature_names_out())
    enr = set(tao_bo_ma_hoa("enriched").fit(X).named_steps["ma_hoa"].get_feature_names_out())
    assert not raw & set(ENRICHED_COLS)
    assert set(ENRICHED_COLS) <= enr
    assert raw <= enr


@pytest.mark.parametrize("kt", ["smote_nc", "kmeans_smote", "rose_tomek", "gan"])
def test_dac_trung_lam_giau_khop_thuoc_tinh_goc(ket_qua, mau, kt):
    """Với mẫu tổng hợp, 8 đặc trưng làm giàu (đã mã hóa) khớp giá trị tính lại độc lập từ thuộc tính gốc."""
    X, _, _ = mau
    s = ket_qua[kt]
    s = s[s["is_synthetic"] == 1][FEATURES].reset_index(drop=True)
    bo = tao_bo_ma_hoa("enriched").fit(X)
    enc = bo.named_steps["ma_hoa"]
    M = pd.DataFrame(ma_hoa(bo, s), columns=enc.get_feature_names_out())
    sc = enc.named_transformers_["scale"]
    cot_sc = list(sc.feature_names_in_)
    goc_sc = pd.DataFrame(sc.inverse_transform(M[cot_sc]), columns=cot_sc).round().astype(int)
    yes = {c: (s[c] == "Yes").astype(int) for c in ["high_bp", "high_cholesterol", "heart_disease", "heart_attack",
                                                    "kidney_disease", "asthma"]}
    como = sum(yes.values()) + (s["diabetes"] == "Yes").astype(int)
    assert (goc_sc["comorbidity_count"] == como).all()
    assert (goc_sc["age_group"] == pd.cut(s["age"], [17, 44, 54, 64, 74, 80], labels=False)).all()
    assert (M["elderly_hypertension"] == ((s["age"] >= 65) & (s["high_bp"] == "Yes")).astype(int)).all()
    assert (M["cardiac_history"] == ((yes["heart_attack"] + yes["heart_disease"]) > 0).astype(int)).all()
    assert (M["poor_self_rated_health"] == s["general_health"].isin(["Fair", "Poor"]).astype(int)).all()
    assert (M["frequent_physical_distress"] == (s["physical_health_days"] >= 14).astype(int)).all()
    assert (M["frequent_mental_distress"] == (s["mental_health_days"] >= 14).astype(int)).all()
    lr = (s["smoking_status"].str.startswith("Current").astype(int) + (s["heavy_drinking"] == "Yes").astype(int)
          + (s["physical_activity"] == "No").astype(int) + (s["bmi_category"] == "Obese").astype(int))
    assert (goc_sc["lifestyle_risk_score"] == lr).all()
    assert tao_dac_trung(s)[ENRICHED_COLS].notna().all().all()


def test_giai_ma_raw_khu_dao(mau):
    X, _, _ = mau
    bo = tao_bo_ma_hoa("raw").fit(X)
    assert giai_ma_raw(bo, ma_hoa(bo, X)).astype(str).equals(X[FEATURES].astype(str))


def test_kiem_tra_phat_hien_loi(mau):
    """Bộ kiểm tra sau khi xuất phải bắt được rò rỉ fold kiểm định và Tomek xóa nhầm lớp 1."""
    X_all, y_all = nap_train()
    _, y, rid = mau
    folds = tao_folds(y, rid)
    vt = vi_tri_huan_luyen(folds, "cv_0")
    df = can_bang_tho("rose_tomek_oversample", X_all.iloc[rid[vt]], y_all[rid[vt]], rid[vt], TC_NHANH)

    def ghi(d):
        return {"rows": len(d), "n_synthetic": int(d["is_synthetic"].sum()),
                "class_counts": {str(k): int(v) for k, v in d[TARGET].value_counts().sort_index().items()}}
    assert kiem_tra_file(df, "rose_tomek_oversample", "cv_0", folds, X_all, y_all, ghi(df)) == []
    lo = df.copy()
    lo.loc[0, "row_id"] = int(folds["row_id"][folds["cv_fold"] == 0].iloc[0])  # dòng của fold kiểm định
    assert any("rò rỉ" in l for l in kiem_tra_file(lo, "rose_tomek_oversample", "cv_0", folds, X_all, y_all, ghi(lo)))
    lo = df.copy()
    lo.loc[lo.index[lo[TARGET] == 1][0], "keep_raw"] = 0
    assert any("lớp 1" in l for l in kiem_tra_file(lo, "rose_tomek_oversample", "cv_0", folds, X_all, y_all, ghi(lo)))
    lo = df.copy()
    lo.loc[lo.index[-1], "employment"] = "Astronaut"
    assert any("employment" in l for l in kiem_tra_file(lo, "rose_tomek_oversample", "cv_0", folds, X_all, y_all, ghi(lo)))


def test_ap_bootstrap_khop_sklearn():
    from sklearn.metrics import average_precision_score
    from tong_hop import ap_trong_so
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.05).astype(int)
    s = np.round(rng.random(3000) + y * 0.3, 2)  # làm tròn để có điểm hòa
    W = rng.multinomial(3000, np.full(3000, 1 / 3000), size=5).astype(float)
    ky_vong = [average_precision_score(y, s, sample_weight=w) for w in W]
    assert np.allclose(ap_trong_so(y, s, W), ky_vong)


@pytest.mark.slow
def test_inline_va_file_cho_cung_ket_qua(tmp_path):
    """smote_nc trên --sample 2000: sinh trực tiếp (kiểu cũ) và đọc file đã xuất cho cùng kết quả."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}
    bal = tmp_path / "balanced"

    def chay(*args):
        r = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    chay("src/export_balanced.py", "--technique", "smote_nc", "--sample", "2000", "--out-dir", str(bal))
    for che_do, out in [([], tmp_path / "file"), (["--inline"], tmp_path / "inline")]:
        chay("src/chay.py", "--technique", "smote_nc", "--feature-set", "raw", "--balanced-dir", str(bal),
             "--out-dir", str(out), "--models", "decision_tree", "knn", *che_do)
    for m in ("decision_tree", "knn"):
        a = np.load(tmp_path / "file" / "raw" / "smote_nc" / f"{m}.npz")
        b = np.load(tmp_path / "inline" / "raw" / "smote_nc" / f"{m}.npz")
        for k in ("oof", "val", "test"):
            assert np.array_equal(a[k], b[k]), (m, k)
        ja = json.loads((tmp_path / "file" / "raw" / "smote_nc" / f"{m}.json").read_text(encoding="utf-8"))
        jb = json.loads((tmp_path / "inline" / "raw" / "smote_nc" / f"{m}.json").read_text(encoding="utf-8"))
        assert ja["test"] == jb["test"] and ja["tham_so"] == jb["tham_so"]


@pytest.mark.slow
def test_paper_mlp_dung_lai_ket_qua_ma_tran(tmp_path):
    """focal_loss: paper_models MLP dùng lại MLP của ma trận (enriched) khi khớp; lệch cấu hình thì huấn luyện lại."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}
    bal, out = tmp_path / "balanced", tmp_path / "out"

    def chay(*args):
        r = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        return r.stdout
    chay("src/export_balanced.py", "--validate-only", "--sample", "2000", "--out-dir", str(bal))
    chay("src/chay.py", "--technique", "focal_loss", "--feature-set", "enriched", "--balanced-dir", str(bal),
         "--out-dir", str(out))
    paper = ["src/chay.py", "--technique", "focal_loss", "--paper-models", "--models", "mlp", "--balanced-dir",
             str(bal), "--out-dir", str(out)]
    log = chay(*paper)
    nguon, dich = out / "enriched" / "focal_loss", out / "paper_models" / "focal_loss"
    assert "dùng lại" in log
    rc = json.loads((dich / "run_config.json").read_text(encoding="utf-8"))
    assert rc["reused_from"]["mlp"]["mlp.npz_sha256"] == sha256_file(nguon / "mlp.npz")
    assert sha256_file(dich / "mlp.npz") == sha256_file(nguon / "mlp.npz")
    kq = json.loads((dich / "mlp.json").read_text(encoding="utf-8"))
    assert kq["model_group"] == "bai_bao" and "reused_from" in kq

    # lệch cấu hình (giả lập nguồn chạy với commit khác) → huấn luyện bình thường, không ghi reused_from
    import shutil
    shutil.rmtree(dich)
    path = nguon / "run_config.json"
    rc = json.loads(path.read_text(encoding="utf-8"))
    rc["config"]["git_commit"] = "khac"
    path.write_text(json.dumps(rc), encoding="utf-8")
    log = chay(*paper)
    assert "không dùng lại được" in log and "git_commit" in log
    rc = json.loads((dich / "run_config.json").read_text(encoding="utf-8"))
    assert "reused_from" not in rc
    assert "reused_from" not in json.loads((dich / "mlp.json").read_text(encoding="utf-8"))

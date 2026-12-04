# Hướng dẫn chạy mô hình (giai đoạn 2), dành cho thành viên nhóm 9

Dữ liệu đã cân bằng được nhóm trưởng xuất **một lần** (giai đoạn 1) rồi chia qua Drive. Mỗi bạn chỉ chạy mô
hình trên các file đó, nên kết quả giữa các máy dùng đúng cùng dữ liệu, cùng fold và cùng code.

## 1. Lấy đúng phiên bản code

```bash
git fetch --tags
git checkout v2-freeze        # mọi người chạy đúng tag này
```

Không sửa file nào trong `src/`. Nếu có thay đổi chưa commit trong `src/`, `run_config.json` sẽ ghi
`git_dirty: true` và kết quả có thể bị loại khi tổng hợp.

## 2. Cài môi trường (Python 3.13)

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows; Linux/Mac: source .venv/bin/activate
pip install -r requirements-can-bang.txt
```

Máy Windows có GPU NVIDIA và muốn dùng GPU: cài torch bản CUDA theo hướng dẫn tại pytorch.org **trước**,
rồi mới cài `requirements-can-bang.txt`. Phần lớn mô hình chỉ cần CPU. Chỉ TabNet, DNN và CNN 1D nên chạy
GPU; nếu máy bạn không có GPU, dùng `notebooks/run_on_colab.ipynb` (mục 6).

Kiểm tra nhanh:

```bash
python -m pytest tests -q -m "not slow"
```

## 3. Tải dữ liệu đã cân bằng từ Drive

Tải về **đúng** cấu trúc sau, trong thư mục gốc repo:

```
data/balanced/
├── folds.csv            # bắt buộc với MỌI kỹ thuật
├── manifest.json        # bắt buộc với MỌI kỹ thuật
├── validation_report.txt
└── <technique>/         # chỉ cần thư mục của kỹ thuật bạn chạy
    ├── manifest.json
    ├── tune_0.csv.gz … tune_2.csv.gz
    ├── cv_0.csv.gz … cv_4.csv.gz
    └── full.csv.gz
```

- `no_balancing`, `cost_sensitive`, `focal_loss` không sinh mẫu nên **chỉ cần** `folds.csv` và `manifest.json`.
- Không giải nén các file `.csv.gz` và không mở rồi lưu lại bằng Excel, vì làm vậy sẽ đổi sha256.
- Trước khi chạy, `chay.py` tự kiểm tra hash của `train_clean.csv`, `folds.csv` và sha256 của cả 9 file. Nếu
  lệch, chương trình dừng và in rõ file nào lệch. Khi đó hãy tải lại file đó từ Drive.

## 4. Lệnh chạy

Mỗi kỹ thuật có **hai** lần chạy cho ma trận 4 trường hợp. Kỹ thuật nào có mô hình theo bài báo thì chạy thêm
**một** lần nữa:

```bash
python src/chay.py --technique <technique> --feature-set raw
python src/chay.py --technique <technique> --feature-set enriched
python src/chay.py --technique <technique> --paper-models          # nếu kỹ thuật có trong bảng dưới
```

| Kỹ thuật (`--technique`) | Bài báo | Mô hình theo bài báo (`--paper-models`) |
|---|---|---|
| `no_balancing` | – (baseline TH1, TH2) | – |
| `cost_sensitive` | Ding et al. 2025 | xgboost, logistic_regression, lightgbm, catboost, gaussian_nb, mlp |
| `rose_tomek` | Lee et al. 2025 (ROSE theo R) | linear_svm, elastic_net, xgboost, dnn, cnn_1d |
| `rose_tomek_oversample` | Lee et al. 2025 (ROSE bản v1, đã sửa Tomek) | như `rose_tomek` |
| `kmeans_smote` | Aouragh et al. 2025 | linear_svm, gradient_boosting |
| `ctgan` | Sadik et al. 2026 (thành phần) | – |
| `smote_nc` | Sadik et al. 2026 (thành phần) | – |
| `gan` | Al-Qerem et al. 2026 | linear_svm, logistic_regression |
| `gan_x3` | Al-Qerem et al. 2026 (TD-AUG ×3, **chỉ** `--paper-models`) | decision_tree, knn, random_forest, linear_svm, logistic_regression |
| `focal_loss` | Sadik et al. 2026 | mlp, tabnet |
| `ctgan_smotenc_focal` | Sadik et al. 2026 | mlp, tabnet |

Một số tùy chọn khác:
- `--models decision_tree knn`: chỉ chạy một số mô hình trong nhóm. Stacking cần đủ 4 mô hình con.
- `--n-jobs 4`: giới hạn số luồng CPU.
- Bị ngắt giữa chừng: chạy lại **đúng lệnh cũ**. Mô hình đã xong sẽ được bỏ qua.
- `gan_x3` chỉ chạy với `--paper-models`, không chạy `--feature-set raw/enriched`.
- MLP của bài 1 dùng batch 32 nên chậm trên CPU; nếu không có GPU thì chạy trên Colab.
- `focal_loss` và `ctgan_smotenc_focal` với `--feature-set raw/enriched`: cả 5 mô hình chung là N/A (Focal Loss
  không áp dụng được), nhưng lệnh vẫn chạy **MLP** (Focal Loss) cho ma trận 4 trường hợp. `no_balancing` cũng
  chạy thêm MLP (BCE thường) làm baseline. MLP batch 32 chậm trên CPU; xem mục 6 nếu cần GPU.

Chạy thử trước cho quen (vài phút): nhóm trưởng chia thêm thư mục `data/balanced_smoke/`.

```bash
python src/chay.py --technique smote_nc --feature-set raw --balanced-dir data/balanced_smoke --out-dir results/smoke_test
```

## 5. Nộp kết quả

Chỉ nộp các thư mục kỹ thuật **của bạn**, giữ nguyên cấu trúc:

```
results/balancing_v2/raw/<technique>/
results/balancing_v2/enriched/<technique>/
results/balancing_v2/paper_models/<technique>/
```

Mỗi thư mục gồm `<model>.json`, `<model>.npz`, `<model>_params.json` và `run_config.json`. Thư mục `_cache/`
tự xóa khi chạy xong; nếu vẫn còn tức là lần chạy chưa xong. Không nộp `results/smoke_test/` và không nộp
`data/balanced/`.

Nhóm trưởng gộp kết quả bằng `python src/tong_hop.py`. Chương trình sẽ cảnh báo nếu các kết quả khác commit,
khác `folds.csv` hoặc khác manifest dữ liệu.

## 6. Chạy trên Colab (TabNet, DNN, CNN 1D)

Mở `notebooks/run_on_colab.ipynb`, chọn Runtime → GPU, rồi điền tên kỹ thuật ở ô đầu. Notebook sẽ clone repo
đúng tag, gắn Drive, chép `data/balanced/` vào, chạy lệnh và chép kết quả về Drive.

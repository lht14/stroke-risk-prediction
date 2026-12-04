# Hướng dẫn chạy mô hình, dành cho thành viên nhóm 9

Dữ liệu đã cân bằng được Thắng xuất **một lần** (giai đoạn 1, trên Colab GPU) từ `train_clean.csv`, rồi commit
vào `data/balanced/` trên GitHub. Mỗi bạn chỉ chạy mô hình trên các file đó (giai đoạn 2), nên kết quả giữa các
máy dùng đúng cùng dữ liệu, cùng fold và cùng code.

## 1. Lấy đúng phiên bản code

```bash
git fetch --tags
git checkout v2-data          # mọi người chạy đúng tag này: code của v2-freeze + data/balanced/
```

Tag `v2-data` chỉ thêm dữ liệu, `src/` giống hệt `v2-freeze`. **Không chạy giai đoạn 2 trước khi có tag này**, kể
cả `cost_sensitive`, `no_balancing` và `focal_loss`: `run_config.json` ghi commit đang dùng, và `tong_hop.py` cảnh
báo nếu các kết quả khác commit.

Không sửa file nào trong `src/`. Nếu có thay đổi chưa commit trong `src/`, `run_config.json` sẽ ghi
`git_dirty: true` và kết quả có thể bị loại khi tổng hợp.

## 2. Cài môi trường (Python 3.13)

### 2.1 Máy không dùng GPU (Tài, Thảo, Quân; Tâm cũng không cần GPU)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-can-bang.txt
```

### 2.2 Máy dùng GPU NVIDIA (Long bắt buộc)

GPU chỉ có ích cho mô hình PyTorch (MLP, TabNet, DNN, CNN 1D). Long **bắt buộc** phải có torch bản CUDA cho
TabNet. Tâm có GPU nhưng các mô hình của `kmeans_smote` (5 mô hình chung, Linear SVM, Gradient Boosting) đều chạy
CPU, nên cài như mục 2.1 là đủ.

1. Kiểm tra driver: chạy `nvidia-smi`. Dòng trên cùng phải hiện tên GPU và "CUDA Version". Nếu lệnh không chạy,
   cài hoặc cập nhật driver NVIDIA trước.
2. Tạo venv, rồi cài torch bản CUDA **trước**. Vào pytorch.org → Get Started, chọn Stable / Windows / Pip /
   Python / bản CUDA không cao hơn "CUDA Version" của `nvidia-smi`, rồi chép đúng lệnh trang web đưa ra (dạng
   `pip install torch --index-url https://download.pytorch.org/whl/cu1xx`).

   ```bat
   python -m venv .venv
   .venv\Scripts\activate
   REM dán lệnh cài torch CUDA lấy từ pytorch.org vào đây
   ```

3. Cài các thư viện còn lại nhưng **bỏ dòng torch**, để pip không thay torch CUDA bằng bản CPU:

   ```bat
   findstr /v /b "torch==" requirements-can-bang.txt > req_no_torch.txt
   pip install -r req_no_torch.txt
   ```

4. Kiểm tra GPU. Lệnh sau phải in `True` và tên GPU:

   ```bat
   python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

   Khi chạy thật, `run_config.json` của bạn phải có `"device": {"loai": "cuda", ...}`.

### 2.3 Kiểm tra nhanh (mọi người)

```bash
python -m pytest tests -q -m "not slow"
```

## 3. Dữ liệu đã cân bằng

Checkout tag `v2-data` là có sẵn dữ liệu, không cần tải thêm. Cấu trúc:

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
- `.gitattributes` đánh dấu `data/balanced/**` là `-text`, nên git không đổi xuống dòng LF/CRLF của `folds.csv`
  và các `manifest.json` khi checkout trên Windows.
- Trước khi chạy, `chay.py` tự kiểm tra hash của `train_clean.csv`, `folds.csv` và sha256 của cả 9 file. Nếu
  lệch, chương trình dừng và in rõ file nào lệch. Khi đó khôi phục bằng `git checkout v2-data -- data/balanced`.

## 4. Phân công

### 4.1 Thứ tự xuất dữ liệu (giai đoạn 1, Thắng chạy trên Colab GPU)

```
folds.csv → ctgan_smotenc_focal → kmeans_smote → rose_tomek → rose_tomek_oversample → gan → gan_x3 → smote_nc → ctgan
```

- Thắng chạy notebook `notebooks/xuat_du_lieu_can_bang_colab.ipynb` (kernel Colab trong VS Code, runtime GPU). Kết
  quả lưu trên Drive để chạy tiếp được khi Colab ngắt.
- Xuất xong cả 8 kỹ thuật, Thắng tải thư mục về `data/balanced/` trên máy (không cần `_gan_models/`), chạy
  `python src/export_balanced.py --validate-only` và kiểm tra dòng cuối là `Tổng: 0 lỗi`. Sau đó commit
  `data/balanced/`, gắn tag `v2-data`, push cả commit lẫn tag rồi báo cả nhóm.
- `rose_tomek_oversample` xuất ngay sau `rose_tomek` (Tài cần). `gan_x3` xuất ngay sau `gan`, **cùng
  `--out-dir`**, vì hai kỹ thuật dùng chung generator lưu ở `data/balanced/_gan_models/`.

Các lệnh notebook chạy (Colab, xuất thẳng vào Drive):

```bash
OUT=/content/drive/MyDrive/DS317_nhom9/data/balanced
python src/export_balanced.py --validate-only --out-dir $OUT                         # folds.csv + manifest.json
python src/export_balanced.py --technique ctgan_smotenc_focal --out-dir $OUT
python src/export_balanced.py --technique kmeans_smote --out-dir $OUT
python src/export_balanced.py --technique rose_tomek rose_tomek_oversample --out-dir $OUT
python src/export_balanced.py --technique gan gan_x3 --out-dir $OUT
python src/export_balanced.py --technique smote_nc --out-dir $OUT
python src/export_balanced.py --technique ctgan --out-dir $OUT
```

Bị ngắt thì chạy lại đúng lệnh đó: phần nào đã có trong manifest và khớp sha256 sẽ được bỏ qua.

### 4.2 Bảng phân công giai đoạn 2

| Người | Máy | Kỹ thuật | Lệnh (`--technique <kt>` + …) | Mô hình theo bài báo |
|---|---|---|---|---|
| **Long** | i7-12700H, RTX 3050 4GB, **torch CUDA bắt buộc** | `ctgan_smotenc_focal` | `--feature-set raw`; `--feature-set enriched`; `--paper-models` | bài 1: mlp (dùng lại kết quả enriched), tabnet |
| **Tâm** | i5-12500H, GPU 4GB (không cần) | `kmeans_smote` | `--feature-set raw`; `--feature-set enriched`; `--paper-models` | bài 5: linear_svm, gradient_boosting |
| **Tài** | i5-12450H | `rose_tomek` | `--feature-set raw`; `--feature-set enriched`; `--paper-models` | bài 3: linear_svm, elastic_net, xgboost, dnn, cnn_1d |
|  |  | `rose_tomek_oversample` | `--feature-set enriched` | – (chỉ để so với v1) |
| **Thảo** | i7-1355U, MX550 | `gan` | `--feature-set raw`; `--feature-set enriched` | – |
|  |  | `gan_x3` | `--paper-models` (**chỉ** lệnh này) | bài 2: decision_tree, knn, random_forest, linear_svm, logistic_regression |
| **Quân** | i5-1245U | `cost_sensitive` | `--feature-set raw`; `--feature-set enriched`; `--paper-models` | bài 4: xgboost, logistic_regression, lightgbm, catboost, gaussian_nb, mlp |
| **Thắng** | Colab GPU + máy riêng | giai đoạn 1 (mục 4.1) | | |
|  |  | `no_balancing` | `--feature-set raw`; `--feature-set enriched` (có MLP baseline BCE) | – |
|  |  | `smote_nc`, `ctgan` | `--feature-set raw`; `--feature-set enriched` | – |
|  |  | `focal_loss` | `--feature-set raw`; `--feature-set enriched`; `--paper-models` (Colab GPU vì có TabNet) | bài 1: mlp (dùng lại kết quả enriched), tabnet |

Ví dụ lệnh đầy đủ: `python src/chay.py --technique kmeans_smote --feature-set raw`.

**Long chạy trước 1 epoch TabNet trên GPU** để biết thời gian, rồi báo Thắng:

```bat
python src/do_thoi_gian.py --technique ctgan_smotenc_focal --model tabnet
```

Với `ctgan_smotenc_focal` và `focal_loss`, chạy `--feature-set enriched` **trước** `--paper-models`. Khi đó MLP
của nhóm bài báo dùng lại kết quả MLP của ma trận (cùng dữ liệu, cùng cấu hình bài 1) thay vì huấn luyện lại, và
`run_config.json` ghi `reused_from`. Nếu cấu hình hoặc hash dữ liệu không khớp, chương trình tự huấn luyện bình
thường.

### 4.3 Thời gian ước lượng

Đây là ước lượng **thô**. Thời gian của 5 mô hình chung lấy từ lần chạy v1 (CPU 12 luồng, khoảng 1,5–2 giờ cho
mỗi kỹ thuật và mỗi bộ đặc trưng); máy dòng U tính chậm hơn khoảng 1,5 lần. **CTGAN, MLP batch 32 và TabNet là số
đo trên CPU** (10 luồng, fold kích thước thật); trên GPU sẽ nhanh hơn nhưng chưa đo.

| Người | Việc | Ước lượng |
|---|---|---|
| Long | `ctgan_smotenc_focal` raw và enriched (chỉ MLP, khoảng 574k dòng mỗi fold) | 2–4 giờ (MLP batch 32: 33 giây/epoch đo trên CPU) |
|  | paper models: TabNet | **khoảng 10 giờ nếu chạy CPU** (237 giây/epoch đo trên CPU); trên GPU nhanh hơn, đo bằng `do_thoi_gian.py` |
| Tâm | `kmeans_smote` raw, enriched, paper models | 4–5 giờ |
| Tài | `rose_tomek` raw và enriched (ROSE theo R chỉ khoảng n dòng nên nhanh hơn v1) | 2–3 giờ |
|  | paper models (có DNN, CNN 1D chạy CPU) | 2–4 giờ |
|  | `rose_tomek_oversample` enriched | khoảng 2 giờ |
| Thảo | `gan` raw và enriched (máy dòng U) | khoảng 5 giờ |
|  | `gan_x3` paper models (5 mô hình) | 2–3 giờ |
| Quân | `cost_sensitive` raw và enriched (máy dòng U) | 5–6 giờ |
|  | paper models (6 mô hình) | 2–3 giờ |
| Thắng | giai đoạn 1: CTGAN cả hai lớp 300 epoch là phần lâu nhất | đo trên CPU: **khoảng 85 phút/lần fit × 9 ≈ 12,5 giờ**; CTGAN lớp 1 khoảng 1,3 giờ; GAN khoảng 35 phút; các kỹ thuật khác khoảng 1 giờ. Trên Colab GPU nhanh hơn, chưa đo |
|  | `no_balancing`, `smote_nc`, `ctgan` (raw và enriched) | 9–12 giờ |
|  | `focal_loss` raw, enriched (MLP) và paper models | MLP khoảng 1 giờ; TabNet khoảng 2,5 giờ nếu chạy CPU (Colab GPU nhanh hơn) |

## 5. Lưu ý cho máy dòng U (Thảo, Quân) và máy chạy lâu

- **Cắm sạc** suốt lúc chạy. Chạy bằng pin, máy sẽ hạ xung và có thể ngủ giữa chừng.
- Bật **chế độ hiệu năng cao**: Settings → System → Power & battery → Power mode → **Best performance**.
- **Tắt chế độ ngủ** khi cắm sạc (chạy trong cmd):

  ```bat
  powercfg /change standby-timeout-ac 0
  powercfg /change hibernate-timeout-ac 0
  ```

  Gập màn hình cũng không được làm máy ngủ: Control Panel → Power Options → Choose what closing the lid does →
  When plugged in: **Do nothing**.
- Tạm dừng Windows Update (Settings → Windows Update → Pause updates) để máy không tự khởi động lại.
- Kê máy thoáng. Không chạy hai lệnh `chay.py` cùng lúc trên một máy.
- Bị ngắt (mất điện, máy khởi động lại): chạy lại **đúng lệnh cũ**, phần đã xong sẽ được bỏ qua.

## 6. Ghi chú chung về lệnh chạy

- `--models decision_tree knn`: chỉ chạy một số mô hình trong nhóm. Stacking cần đủ 4 mô hình con.
- `--n-jobs 4`: giới hạn số luồng CPU.
- `gan_x3` chỉ chạy với `--paper-models`.
- `focal_loss` và `ctgan_smotenc_focal` với `--feature-set raw/enriched`: cả 5 mô hình chung là N/A (Focal Loss
  không áp dụng được), nhưng lệnh vẫn chạy **MLP** (Focal Loss) cho ma trận 4 trường hợp. `no_balancing` cũng
  chạy thêm MLP (BCE thường) làm baseline.

Chạy thử trước cho quen (vài phút), dùng thư mục `data/balanced_smoke/` mà Thắng chia thêm:

```bash
python src/chay.py --technique smote_nc --feature-set raw --balanced-dir data/balanced_smoke --out-dir results/smoke_test
```

## 7. Nộp kết quả

Chỉ nộp các thư mục kỹ thuật **của bạn**, giữ nguyên cấu trúc:

```
results/balancing_v2/raw/<technique>/
results/balancing_v2/enriched/<technique>/
results/balancing_v2/paper_models/<technique>/
```

Mỗi thư mục gồm `<model>.json`, `<model>.npz`, `<model>_params.json` và `run_config.json`. Thư mục `_cache/`
tự xóa khi chạy xong; nếu vẫn còn tức là lần chạy chưa xong. Không nộp `results/smoke_test/` và không sửa
`data/balanced/`.

Thắng gộp kết quả bằng `python src/tong_hop.py`. Chương trình sẽ cảnh báo nếu các kết quả khác commit, khác
`folds.csv` hoặc khác manifest dữ liệu.

## 8. Chạy trên Colab (TabNet, DNN, CNN 1D)

Mở `notebooks/run_on_colab.ipynb`, chọn Runtime → GPU, rồi điền tên kỹ thuật ở ô đầu. Notebook sẽ clone repo
đúng tag `v2-data` (đã có sẵn `data/balanced/`), gắn Drive, chạy lệnh và chép kết quả về Drive.

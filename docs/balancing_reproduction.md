# Tái lập các kỹ thuật cân bằng dữ liệu (v2)

Dữ liệu: BRFSS 2023. Train lấy từ `train_clean.csv` (189.623 dòng, khoảng 5,40% đột quỵ). Val có 30.903 dòng
và test có 30.904 dòng, cả hai khoảng 4,27%. Cân bằng chỉ áp dụng cho phần huấn luyện của từng fold. Val và
test giữ phân bố gốc; val chỉ dùng để chọn ngưỡng F2.

## 1. Nguyên tắc chọn tham số

Bài báo công bố tham số nào thì dùng đúng tham số đó. Chỗ bài không công bố thì dùng mặc định của công cụ hoặc
thư viện mà bài dùng, không tự đặt giá trị riêng. Siêu tham số mô hình của bài 3, 4, 5 không được công bố (các
bài chỉ nói có dùng grid hoặc random search), nên giữ quy trình dò chung của nhóm theo PR-AUC để mọi kỹ thuật so
sánh được với nhau. Cột **Nguồn** trong các bảng dưới nhận một trong các giá trị: *bài báo*, *mặc định thư viện*,
*quy trình nhóm*, *lệch có chủ đích*, *GIẢ ĐỊNH* (chưa có nguồn), *CHỜ DUYỆT*.

## 2. Bảng đối chiếu

| Bài báo | Kỹ thuật | Khóa | Trung thành ở đâu | Lệch ở đâu và lý do |
|---|---|---|---|---|
| Lee et al. 2025 (bài 3) | ROSE + Tomek | `rose_tomek` | Cài lại `ROSE::ROSE()` của R: sinh một tập mới cho cả hai lớp, băng thông riêng từng lớp, sau đó Tomek chỉ xóa lớp 0 (giống `ubTomek`). Chỉ chạy trên train. | Biến số được `lam_tron` về số nguyên. Tomek chạy riêng trên không gian raw và enriched. Chọn tham số theo PR-AUC thay vì accuracy. |
| Lee et al. 2025 (bài 3) | ROSE oversample + Tomek | `rose_tomek_oversample` | Giống cách v1 nhưng **đã sửa lỗi Tomek**: ở v1, `TomekLinks()` mặc định xóa lớp 1 khi hai lớp hòa nhau. | Không phải `ROSE()` của R. Giữ để so sánh với v1. |
| Aouragh et al. 2025 (bài 5) | K-Means SMOTE | `kmeans_smote` | Dùng `imblearn.KMeansSMOTE` với tham số mặc định, trên dữ liệu đã mã hóa và chuẩn hóa. Test giữ phân bố gốc. | Sinh trên 17 thuộc tính raw rồi giải mã (ở v1, 100% mẫu tổng hợp có giá trị lẻ). `cluster_balance_threshold` không dùng được mặc định (xem 3.3). Không dùng metaheuristic. |
| Sadik et al. 2026 (bài 1) | SMOTE-NC | `smote_nc` | SMOTE-NC trên dữ liệu hỗn hợp, tham số mặc định. | Chạy riêng như một thí nghiệm "thành phần". `general_health` được coi là biến danh nghĩa. |
| Sadik et al. 2026 (bài 1) | CTGAN | `ctgan` | Dùng CTGAN với tham số mặc định. | Thí nghiệm "thành phần": chỉ fit trên lớp 1 của phần huấn luyện. |
| Sadik et al. 2026 (bài 1) | CTGAN + SMOTE-NC + Focal | `ctgan_smotenc_focal` | Thứ tự đúng như bài: CTGAN fit trên cả hai lớp, rồi SMOTE-NC đưa về 1:1, rồi huấn luyện MLP/TabNet với Focal Loss α = 0,25, γ = 2. MLP và TabNet dùng cấu hình bài công bố. | CTGAN fit sau khi chia fold (bài fit trước, gây rò rỉ). CTGAN chỉ sinh ×1 số dòng train (bài ≈ ×13,7, không khả thi với 190k dòng). |
| Sadik et al. 2026 (bài 1) | Focal Loss | `focal_loss` | α = 0,25, γ = 2, MLP và TabNet theo bài, không resampling. | Early stopping chỉ dùng khi dò tham số; CV và lần huấn luyện cuối dùng số epoch đã chọn (để tránh rò rỉ). |
| Al-Qerem et al. 2026 (bài 2) | GAN thường | `gan` | Generator sinh mẫu đột quỵ từ nhiễu, Discriminator phân biệt thật và giả, loss BCE. Chỉ fit trên lớp 1. | Tăng đến tỉ lệ 1:1 (theo quy trình nhóm) để dùng trong ma trận 4 trường hợp. Kiến trúc là **GIẢ ĐỊNH**. |
| Al-Qerem et al. 2026 (bài 2) | GAN TD-AUG ×3 | `gan_x3` | TD-AUG như bài: số ca đột quỵ sau tăng cường = 3 × n1. Dùng **cùng generator** với `gan` cho mỗi fold. Chạy với 5 mô hình của bài (DT, KNN, RF, SVM, LR). | Chỉ có trong `paper_models`. SVM dùng kernel tuyến tính. |
| Ding et al. 2025 (bài 4) | Cost-sensitive | `cost_sensitive` | Không resampling. `scale_pos_weight = n_neg/n_pos` cho XGBoost và LightGBM, LR dùng `class_weight='balanced'`, 5-fold stratified. | KNN là N/A. Không làm LASSO (bước chọn đặc trưng). |

## 3. Tham số và nguồn

### 3.1 Bài 1 (Sadik et al. 2026)

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Focal Loss α, γ | 0,25 và 2,0 (cố định, không dò) | bài báo |
| MLP | 1 lớp ẩn 64 ReLU, Dropout 0,2, Adam lr 0,001, batch 32, tối đa 50 epoch, early stopping patience 5 | bài báo |
| Cách dùng early stopping của MLP/TabNet | dừng sớm trên fold dò tham số; CV và lần huấn luyện cuối dùng trung vị số epoch tốt nhất | lệch có chủ đích (tránh rò rỉ) |
| TabNet n_steps, lambda_sparse, virtual_batch_size, batch_size, lr | 5; 1e-4; 128; 1024; 0,001 | bài báo |
| TabNet n_d = n_a, gamma, max_epochs, patience | 8; 1,3; 200; 10 | mặc định thư viện (pytorch-tabnet) |
| CTGAN epochs, batch_size | 300, 500 | mặc định thư viện (ctgan) |
| Thứ tự CTGAN (cả hai lớp) → SMOTE-NC 1:1 → Focal | | bài báo |
| Lượng CTGAN sinh thêm | ×1 số dòng phần huấn luyện (bài ≈ ×13,7) | lệch có chủ đích |
| CTGAN fit sau khi chia fold | | lệch có chủ đích (tránh rò rỉ) |
| SMOTE-NC k_neighbors | 5 | mặc định thư viện (imblearn) |
| `ctgan` thành phần: fit chỉ trên lớp 1 | | lệch có chủ đích (thí nghiệm thành phần) |

### 3.2 Bài 2 (Al-Qerem et al. 2026)

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Toàn bộ kiến trúc và huấn luyện GAN (liệt kê ở bảng dưới) | `GAN_CAU_HINH` trong `src/cau_hinh.py`, mã ở `src/gan.py` | **GIẢ ĐỊNH**: bài không công bố, nhóm không có `sota-gans-long.ipynb`, GAN tự viết nên không có mặc định thư viện |
| `gan`: tỉ lệ 1:1 | | quy trình nhóm |
| `gan_x3`: n1 sau tăng cường = 3 × n1 | | bài báo |
| Mô hình | DT, KNN, RF, SVM (tuyến tính, có hiệu chỉnh), LR, dò tham số theo PR-AUC | bài báo (danh sách); quy trình nhóm (tham số); SVM tuyến tính là lệch |

Kiến trúc GAN (toàn bộ là **GIẢ ĐỊNH**, theo thiết lập phổ biến của GAN gốc / DCGAN cho dữ liệu bảng):

| Thành phần | Giá trị |
|---|---|
| Dữ liệu huấn luyện | Chỉ mẫu lớp 1 của phần huấn luyện mỗi fold (mỗi phần tune_k / cv_k / full fit một generator) |
| Mã hóa đầu vào (46 chiều) | 3 biến số (age, physical_health_days, mental_health_days) đưa về [−1, 1] theo `NUM_RANGE`; 14 biến phân loại one-hot theo `CAT_DOMAIN` (43 cột) |
| Nhiễu z | N(0, I), 64 chiều |
| Generator | Linear(64→256) – BatchNorm – ReLU – Linear(256→256) – BatchNorm – ReLU – Linear(256→46) |
| Đầu ra Generator | Biến số qua tanh. Mỗi biến phân loại có một khối logits: khi huấn luyện dùng Gumbel-softmax mềm (τ = 0,2); khi sinh thì lấy mẫu theo softmax rồi giải mã về `CAT_DOMAIN`. Biến số được đưa về thang gốc rồi qua `lam_tron` |
| Discriminator | Linear(46→256) – LeakyReLU(0,2) – Dropout(0,3) – Linear(256→256) – LeakyReLU(0,2) – Dropout(0,3) – Linear(256→1) |
| Hàm mất mát | BCE-with-logits (GAN gốc, Goodfellow et al. 2014); Generator dùng dạng non-saturating |
| Tối ưu | Adam, lr = 2e-4, β = (0,5; 0,999) cho cả G và D; 1 bước D : 1 bước G |
| Batch, số epoch | 256 (bỏ lô cuối thiếu), 300 epoch |
| Seed | 42 (nhiễu sinh mẫu dùng seed 43) |
| Dùng chung | `gan` và `gan_x3` nạp cùng một generator cho mỗi phần (`data/balanced/_gan_models/<phần>.pt`); sha256 của generator ghi trong manifest |

### 3.3 Bài 3, 4, 5

| Tham số | Giá trị | Nguồn |
|---|---|---|
| ROSE N, p, hmult.majo, hmult.mino | n_train; 0,5; 1; 1 | mặc định thư viện (`ROSE::ROSE` trong R) |
| Tomek | `sampling_strategy=[0]` (tương đương `ubTomek`) | bài báo |
| K-Means SMOTE sampling_strategy, k_neighbors, kmeans_estimator, density_exponent | 'auto' (1:1); 2; MiniBatchKMeans 8 cụm; 'auto' | mặc định thư viện (imblearn) |
| K-Means SMOTE cluster_balance_threshold | tỉ lệ đột quỵ của phần huấn luyện (≈ 0,054) | **lệch có chủ đích**. Với `'auto'`, ngưỡng = n_cần_sinh / n_tổng / 2 ≈ 0,45 khi cân bằng 1:1, nên không cụm nào đạt với tỉ lệ đột quỵ 5,4% (và cả 4,97% của bài 5). Đã thử 8, 16, 32, 50, 100 cụm trên fold đầy đủ và đều lỗi. Ngưỡng bằng tỉ lệ trung bình nghĩa là "chỉ sinh ở cụm có tỉ lệ đột quỵ cao hơn mức chung", đúng ý tưởng của Douzas et al. 2018. Manifest ghi cho từng file: số cụm, số cụm được chọn và số mẫu sinh ở mỗi cụm. |
| Cost-sensitive | `scale_pos_weight = n_neg/n_pos` (XGBoost, LightGBM); `class_weight='balanced'` (LR, DT, RF, SVM, meta-LR); `sample_weight` balanced (AdaBoost, GNB, HistGB); `auto_class_weights='Balanced'` (CatBoost); `pos_weight` (MLP) | bài báo (XGBoost, LR); quy trình nhóm (còn lại) |
| Siêu tham số mô hình bài 3, 4, 5 | dò 3-fold theo PR-AUC (`KHONG_GIAN` trong `src/mo_hinh.py`) | quy trình nhóm (bài không công bố giá trị) |
| Kiến trúc DNN, CNN 1D (bài 3), MLP (bài 4) | `KHONG_GIAN` trong `src/mo_hinh.py` | quy trình nhóm |
| Gradient Boosting (bài 5) | `HistGradientBoostingClassifier` | lệch có chủ đích (chạy được trên hơn 190k dòng) |
| SVM (bài 2, 5) | `LinearSVC` cộng hiệu chỉnh sigmoid | lệch có chủ đích (kernel không khả thi). Với bài 3 thì trung thành vì bài dùng kernel tuyến tính |

### 3.4 MLP trong ma trận 4 trường hợp

`no_balancing`, `focal_loss` và `ctgan_smotenc_focal` chạy thêm MLP trong nhóm chung, ở cả raw và enriched. Cả ba
dùng **cùng kiến trúc MLP của bài 1** (64 ReLU, Dropout 0,2, Adam 0,001, batch 32, tối đa 50 epoch, patience 5):
`no_balancing` dùng BCE thường (baseline TH1/TH2), còn hai kỹ thuật kia dùng Focal Loss α = 0,25, γ = 2. Nhờ vậy
khác biệt giữa các trường hợp chỉ đến từ hàm mất mát và dữ liệu. Năm mô hình chung còn lại là N/A với hai kỹ thuật
focal.

Với `focal_loss` và `ctgan_smotenc_focal`, MLP của nhóm mô hình theo bài báo (enriched) chính là MLP của ma trận
(enriched): cùng dữ liệu, cùng cấu hình bài 1. Vì vậy `--paper-models` dùng lại kết quả đó nếu cấu hình chạy, hash
dữ liệu và tham số khớp, và ghi `reused_from` (kèm sha256) vào `run_config.json` và `mlp.json`; nếu không khớp thì
huấn luyện bình thường.

### 3.5 Câu hỏi còn mở

Không còn. Kiến trúc GAN vẫn là GIẢ ĐỊNH, đã được nhóm xác nhận (không có notebook gốc).

## 4. Lệnh tái chạy

```bash
# Giai đoạn 1 (một lần, máy có GPU / Colab)
python src/export_balanced.py --technique all --out-dir data/balanced
# Giai đoạn 2 (mỗi kỹ thuật)
python src/chay.py --technique <technique> --feature-set raw
python src/chay.py --technique <technique> --feature-set enriched
python src/chay.py --technique <technique> --paper-models
# Tổng hợp
python src/tong_hop.py
```

Xem chi tiết trong `docs/run_guide.md`.

## 5. Kết quả trên test

*(Điền sau khi chạy đầy đủ, lấy từ `results/balancing_v2/summary/results.csv`.)*

## 6. Ma trận 4 trường hợp

*(Điền sau khi chạy đầy đủ, lấy từ `four_case_deltas.csv` và `bootstrap_ci.csv`.)*

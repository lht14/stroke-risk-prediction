# Tái lập các kỹ thuật cân bằng dữ liệu (v2)

Dữ liệu: BRFSS 2023. Train lấy từ `train_clean.csv` (189.623 dòng, khoảng 5,40% đột quỵ). Val có 30.903 dòng
và test có 30.904 dòng, cả hai khoảng 4,27%. Cân bằng chỉ áp dụng cho phần huấn luyện của từng fold. Val và
test giữ phân bố gốc; val chỉ dùng để chọn ngưỡng F2.

## 1. Bảng đối chiếu

| Bài báo | Kỹ thuật | Khóa trong code | Trung thành ở đâu | Lệch ở đâu và lý do | Tham số đang dùng |
|---|---|---|---|---|---|
| Lee, Jeon, Seo 2025 (bài 3) | ROSE + Tomek | `rose_tomek` | Cài lại `ROSE::ROSE()` của R: sinh một tập mới cho cả hai lớp, số mẫu lớp 1 ~ Binomial(N, p), băng thông Silverman riêng từng lớp nhân `hmult`, biến phân loại lấy từ hạt giống. Tomek chỉ xóa lớp 0 (giống `ubTomek`). Chỉ chạy trên train. | Biến số được `lam_tron` về số nguyên trong miền hợp lệ, trong khi bài để số thực sau chuẩn hóa. N chưa rõ (**GIẢ ĐỊNH**). Chọn tham số theo PR-AUC thay vì accuracy (lệch có chủ đích). | N = 1,0 × n_train, p = 0,5, hmult = 1; Tomek `sampling_strategy=[0]`, chạy riêng trên không gian raw và enriched |
| Lee et al. 2025 (bài 3) | ROSE oversample + Tomek | `rose_tomek_oversample` | Giống cách v1 nhưng **đã sửa lỗi Tomek**. Ở v1, `TomekLinks()` mặc định xóa mẫu lớp 1 khi hai lớp hòa nhau. | Không phải `ROSE()` của R: chỉ sinh thêm mẫu lớp 1 và giữ lại mẫu gốc. Giữ để so sánh với v1. | RATIO = 1,0 |
| Aouragh et al. 2025 (bài 5) | K-Means SMOTE | `kmeans_smote` | Dùng `imblearn.KMeansSMOTE` trên dữ liệu đã mã hóa và chuẩn hóa. Test giữ phân bố gốc. | Sinh trên 17 thuộc tính đã mã hóa (bộ raw), giải mã, rồi mới tính 8 đặc trưng làm giàu. Ở v1, 100% mẫu tổng hợp có giá trị lẻ. Tham số là **GIẢ ĐỊNH** vì bài không ghi. Không dùng metaheuristic. | k = 5, MiniBatchKMeans 50 cụm, threshold = 0,05, RATIO = 1,0 |
| Sadik et al. 2026 (bài 1) | SMOTE-NC | `smote_nc` | SMOTE-NC trên 17 thuộc tính hỗn hợp. | Chạy riêng như một thí nghiệm "thành phần". `general_health` được coi là biến danh nghĩa. | k = 5, RATIO = 1,0 |
| Sadik et al. 2026 (bài 1) | CTGAN | `ctgan` | Dùng CTGAN cho dữ liệu bảng. | Chỉ fit trên lớp 1 của phần huấn luyện. Bài fit trên toàn bộ dữ liệu trước khi chia, gây rò rỉ, nên ở đây cố ý không làm theo. Số epoch là **GIẢ ĐỊNH**. | epochs = 100, RATIO = 1,0 |
| Sadik et al. 2026 (bài 1) | Focal Loss | `focal_loss` | FL = −α_t (1 − p_t)^γ log p_t cho MLP và TabNet. | Chưa xác nhận được α, γ từ bài, nên dò trên lưới. Early stopping chỉ dùng khi dò tham số; CV và lần huấn luyện cuối dùng số epoch đã chọn. | α ∈ {0,25; 0,5; 0,75}, γ ∈ {0, 1, 2, 3} |
| Sadik et al. 2026 (bài 1) | CTGAN + SMOTE-NC + Focal | `ctgan_smotenc_focal` | Có đủ ba thành phần của bài. | Thứ tự kết hợp là **GIẢ ĐỊNH** [CẦN XÁC NHẬN]: CTGAN sinh 1/2 số mẫu thiếu, sau đó SMOTE-NC chạy trên dữ liệu thật cộng mẫu CTGAN để sinh phần còn lại. Focal Loss nằm ở MLP/TabNet. | như trên |
| Al-Qerem et al. 2026 (bài 2) | GAN thường | `gan` | Generator sinh mẫu lớp đột quỵ từ nhiễu, Discriminator phân biệt thật và giả, loss BCE. Chỉ fit trên lớp 1 của phần huấn luyện. | Toàn bộ kiến trúc là **GIẢ ĐỊNH** vì chưa có `sota-gans-long.ipynb`. Biến phân loại dùng Gumbel-softmax. Mặc định sinh đến RATIO; TD-AUG chạy bằng `--gan-mult 3`. SVM dùng kernel tuyến tính (lệch). | `GAN_CAU_HINH` trong `src/cau_hinh.py` |
| Ding et al. 2025 (bài 4) | Cost-sensitive | `cost_sensitive` | Không resampling. `scale_pos_weight = n_neg/n_pos` cho XGBoost và LightGBM, LR có trọng số, dùng 5-fold stratified. | Dùng `class_weight='balanced'` cho DT, RF, LR, SVM (tương đương về tỉ lệ trọng số). KNN là N/A. Không làm LASSO (đó là bước chọn đặc trưng). | w1/w0 = n0/n1 |

## 2. Các chỗ GIẢ ĐỊNH và câu hỏi còn mở

1. `rose_tomek`: N của `ROSE()`. Bài sinh 54.000 mẫu từ tập 43.400 mẫu, đang để N = n_train.
2. `kmeans_smote`: k_neighbors, số cụm, cluster_balance_threshold.
3. `ctgan`, `ctgan_smotenc_focal`: số epoch CTGAN; thứ tự và tỉ lệ chia giữa CTGAN và SMOTE-NC; nên fit CTGAN
   trên lớp 1 hay trên cả hai lớp rồi sinh có điều kiện.
4. `focal_loss`: α và γ của bài (hiện đang dò trên lưới).
5. `gan`: kiến trúc G/D, số epoch, learning rate, số mẫu sinh, cách hiểu ×k của TD-AUG (đang hiểu là sinh thêm
   k × n_lớp1).
6. Kiến trúc MLP, DNN, CNN 1D, TabNet (bài không ghi hoặc sheet không có).
7. `gradient_boosting` dùng `HistGradientBoostingClassifier` thay cho `GradientBoostingClassifier` để chạy được
   trên hơn 190k dòng.
8. `linear_svm` dùng `LinearSVC` cộng hiệu chỉnh sigmoid. Với bài 3 thì trung thành (kernel tuyến tính); với
   bài 2 và bài 5 thì lệch.

## 3. Lệnh tái chạy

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

## 4. Kết quả trên test

*(Điền sau khi chạy đầy đủ, lấy từ `results/balancing_v2/summary/results.csv`.)*

## 5. Ma trận 4 trường hợp

*(Điền sau khi chạy đầy đủ, lấy từ `four_case_deltas.csv` và `bootstrap_ci.csv`.)*

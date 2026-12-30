# Báo Cáo Tổng Hợp Phần Thực Hiện — DenseNet121 trên CIFAR-10

* **Dự án:** `Prac2-DeepLearning-UTH-CIFAR10`
* **Sinh viên thực hiện:** Dương Gia Bảo (`@duonggiabao296-wq`)
* **Phụ trách:** **Issue `#4`** (DenseNet121 — Transfer Learning & Fine-tuning)
* **Nhánh Git:** `feat/densenet121`
* **Môi trường chạy thực tế:** Windows, VS Code (`.venv`, Python `3.14.6`), PyTorch `2.11.0+cu128`, GPU `NVIDIA GeForce RTX 4060 Laptop GPU`

---

## 1. Những gì bạn đã hoàn thành

### 1.1. Thiết kế & Xây dựng 5 Module độc lập (đã Commit & Unit Test)
Toàn bộ mã nguồn được tách riêng thành 5 module theo chuẩn quy trình kỹ thuật, có xử lý lỗi (error handling), kiểm tra kiểu dữ liệu và bộ test `pytest` chạy độc lập:

| STT | Module / File | File Test | Kết quả `pytest` | Commit Git | Chức năng chính |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 0 | `src/densenet_env.py` | `tests/test_densenet_env.py` | `15 passed` | `1c2188a` | Cố định `seed=42`, nhận diện GPU CUDA/CPU, tự tạo thư mục `data/`, `checkpoints/`, `runs/`, `report/`. |
| 1 | `src/densenet_data.py` | `tests/test_densenet_data.py` | `40 passed` | `8515385` | Tải CIFAR-10 độc lập, `Resize(224, 224)`, chuẩn hóa ImageNet, tách Train/Val cố định (`90%/10%`) và kiểm tra `0%` data leakage. |
| 2 | `src/densenet_model.py` | `tests/test_densenet_model.py` | `37 passed` | `23a4710` | Khởi tạo pre-trained `DenseNet121` cho 10 lớp, hỗ trợ 2 chế độ **TL** (`tl`) và **FT** (`ft`), hàm `summarize_model` thống kê tham số từng khối. |
| 3 | `src/densenet_trainer.py` | `tests/test_densenet_trainer.py` | `24 passed` | `08cf3b5` | Vòng lặp Train/Val (`Adam`/`SGD`), khóa thống kê `BatchNorm2d` đóng băng ở chế độ `eval()`, ghi log TensorBoard vào `runs/`, lưu Best Model `.pth`. |
| 4 | `src/densenet_eval.py` | `tests/test_densenet_eval.py` | `37 passed` | `55e8817` | Tải Best Model (`weights_only=True`), đánh giá Test Set (`Accuracy`, `Precision`, `Recall`, `F1`), phân tích `top_errors`, vẽ Confusion Matrix (`Agg` backend) và xuất JSON. |

* **Tổng số unit test:** **153 test cases** (đã pass riêng lẻ trên từng module).

### 1.2. Notebook thực nghiệm & Sản phẩm đầu ra (`notebooks/03_densenet121.ipynb`)
* Đã chạy trọn vẹn trên **full CIFAR-10**: `Train: 45,000` | `Val: 5,000` | `Test: 10,000` (`support = 1000` mỗi lớp, `0` mẫu trùng giữa Train và Val).
* Đã tạo đủ các sản phẩm (đang ở trạng thái untracked trong `git status`, sẵn sàng commit):
  * `notebooks/03_densenet121.ipynb`
  * `report/densenet121_learning_curves.png`
  * `report/densenet121_tl_cm.png` & `report/densenet121_tl_cm_norm.png`
  * `report/densenet121_ft_cm.png` & `report/densenet121_ft_cm_norm.png`
  * `report/densenet121_results.json`
  * `runs/densenet121_tl/` & `runs/densenet121_ft/` (log TensorBoard)
  * `checkpoints/densenet121_tl_best.pth` & `checkpoints/densenet121_ft_best.pth` (đã được `.gitignore` chặn đẩy lên GitHub)

---

## 2. Kết quả thực nghiệm chính (Số liệu chạy thật trên full CIFAR-10)

### 2.1. Thống kê kiến trúc DenseNet121
* **Tổng số tham số:** `6,964,106`
* **Transfer Learning (`tl`):** `10,250` trainable (`0.15%`) — chỉ mở băng `classifier`.
* **Fine-tuning (`ft`):** `2,170,378` trainable (`31.17%`) — mở băng `features.denseblock4`, `features.norm5` và `classifier`.

### 2.2. Bảng so sánh hiệu năng Test Set (`10,000` ảnh)

| Tiêu chí | Transfer Learning (`tl`) | Fine-tuning (`ft`) | Chênh lệch (`FT - TL`) |
| :--- | :---: | :---: | :---: |
| Tham số huấn luyện / Tổng | `10,250 / 6,964,106 (0.15%)` | `2,170,378 / 6,964,106 (31.17%)` | `+2,160,128 (+31.02%)` |
| Thời gian huấn luyện (giây) | `664.34` | `723.37` | `+59.03 (+8.9%)` |
| Best Epoch / Best Val Acc | `4 / 0.8942` | `4 / 0.9338` | `+0.0396` |
| Test Accuracy | `0.8928` (`8,928/10,000`) | `0.9369` (`9,369/10,000`) | **`+0.0441`** |
| Precision (macro) | `0.8937` | `0.9371` | `+0.0434` |
| Recall (macro) | `0.8928` | `0.9369` | `+0.0441` |
| F1-score (macro) | `0.8929` | `0.9369` | `+0.0440` |
| F1-score (weighted) | `0.8929` | `0.9369` | `+0.0440` |

### 2.3. Phân tích lỗi (`top_errors`) & Confusion Matrix
* **Tổng số ảnh dự đoán sai trên Test Set:** giảm từ `1,072` ảnh (TL) xuống `631` ảnh (FT) — giảm **`41.1%`** số lỗi.
* **Lớp nhận diện tốt nhất (FT):** `ship` (`973/1000`, `97.3%`), `automobile` (`971/1000`, `97.1%`), `airplane` (`958/1000`, `95.8%`), `truck` (`958/1000`, `95.8%`).
* **Cặp nhầm lẫn lớn nhất (cả 2 chiến lược):** `cat ↔ dog`
  * **TL:** `cat → dog` (`106` ca, `10.60%`), `dog → cat` (`85` ca, `8.50%`), `truck → automobile` (`50` ca, `5.00%`), `airplane → ship` (`45` ca, `4.50%`), `bird → deer` (`44` ca, `4.40%`).
  * **FT:** `cat → dog` (`73` ca, `7.30%`), `dog → cat` (`62` ca, `6.20%`), `bird → deer` (`40` ca, `4.00%`), `truck → automobile` (`28` ca, `2.80%`), `cat → deer` (`25` ca, `2.50%`).

---

## 3. Những phần bạn cần phối hợp với bài của người khác

Phần code và thực nghiệm DenseNet121 của bạn đã hoàn tất độc lập. Khi ghép với cả nhóm, bạn chỉ cần làm đúng **3 đầu việc phối hợp** sau:

1. **Với Hoài Nam (Leader — Issue `#1`, `00_base_pipeline.ipynb`):**
   * Mở **Pull Request (PR)** từ nhánh `feat/densenet121` vào `main` và gắn link `Issue #4`.
   * Nhờ Leader đối chiếu lại `src/densenet_data.py` với `00_base_pipeline.ipynb` (kiểm tra có khớp `seed=42`, `val_ratio=0.1`, `Resize 224x224` và `Normalize` chuẩn ImageNet hay không). Nếu nhóm dùng transform/augmentation khác thì chỉ cần cập nhật duy nhất file `src/densenet_data.py`.
2. **Với Thành Danh (Phần 6 — Issue `#5`, TensorBoard tổng hợp):**
   * Bàn giao 2 thư mục log `runs/densenet121_tl/` và `runs/densenet121_ft/` (hoặc báo Thành Danh kéo về từ nhánh GitHub nếu bạn quyết định commit `runs/`).
3. **Với Thành Lưu (Phần 7, 8 — Issue `#6`, Tổng hợp so sánh 3 mô hình):**
   * Gửi file **`report/densenet121_results.json`** kèm bộ ảnh trong `report/` (đặc biệt là `densenet121_ft_cm.png`, `densenet121_ft_cm_norm.png` và `densenet121_learning_curves.png`).

---

## 4. Những phần còn thiếu (thuộc phạm vi của thành viên khác, không phải lỗi của bạn)

Các hạng mục dưới đây **chưa có trong nhánh của bạn** vì được phân công cho các thành viên khác trong nhóm:

* **Pipeline dữ liệu chung của nhóm (`00_base_pipeline.ipynb`):** Thuộc **Hoài Nam (Issue `#1`)**. *(Bạn đã tạm tách riêng bằng `src/densenet_data.py` để làm việc độc lập không phải chờ).*
* **2 mô hình còn lại để so sánh (ví dụ ResNet/VGG/MobileNet tùy phân công nhóm):** Thuộc các thành viên khác phụ trách mô hình tương ứng.
* **Tổng hợp TensorBoard so sánh chung cả 3 mô hình (Phần 6):** Thuộc **Thành Danh (Issue `#5`)**.
* **Bảng so sánh tổng thể 3 mô hình & Báo cáo kết luận chung toàn nhóm (Phần 7, 8):** Thuộc **Thành Lưu (Issue `#6`)**.
* **Cập nhật `README.md` chung của nhóm:** Giữ nguyên để tránh xung đột (merge conflict) khi gộp PR vào `main`.

---

## 5. Checklist hoàn tất cuối cùng của riêng bạn trước khi mở PR

- [ ] Đặt file `AI_USAGE.md` ở thư mục gốc repo (`C:\Users\duong\Prac2-DeepLearning-UTH-CIFAR10\AI_USAGE.md`).
- [ ] Điền nốt 1–2 câu nhận xét về đường cong Train/Val trong **Cell 18** của `notebooks/03_densenet121.ipynb` sau khi xem ảnh `report/densenet121_learning_curves.png`.
- [ ] Commit các file còn untracked (`notebooks/03_densenet121.ipynb`, các file `report/densenet121_*`, `AI_USAGE.md`, và tùy chọn `runs/` nếu nhóm thống nhất commit).
- [ ] Chạy `git push -u origin feat/densenet121` và mở Pull Request trên GitHub gửi Hoài Nam review.
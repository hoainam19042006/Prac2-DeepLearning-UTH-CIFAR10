# Báo cáo Cá nhân — Mô hình DenseNet121 trên CIFAR-10 (Issue #4)

- **Dự án:** `Prac2-DeepLearning-UTH-CIFAR10`
- **Sinh viên thực hiện:** Dương Gia Bảo (`@duonggiabao296-wq`)
- **Nhiệm vụ:** Issue `#4` — Mô hình **DenseNet121** (Phần 2, Phần 5, Phần 7)
- **Nhánh Git làm việc:** `feat/densenet121` (tách biệt hoàn toàn với `main`)
- **Môi trường chạy thực tế:** Windows, VS Code, Python `3.14.6` (`.venv`), PyTorch `2.11.0+cu128`, `NVIDIA GeForce RTX 4060 Laptop GPU` (`cuda`)
- **Phiên bản báo cáo:** Bản cập nhật sau khi đồng bộ với `00_base_pipeline.ipynb` (Leader Hoài Nam)

---

## 1. Đồng bộ với `00_base_pipeline.ipynb` & Ghi chú về `BATCH_SIZE = 32`

Sau khi đối chiếu trực tiếp với `notebooks/00_base_pipeline.ipynb` của Leader Hoài Nam, bài DenseNet121 đã được đồng bộ các tiêu chuẩn sau để đảm bảo so sánh công bằng với ResNet18, VGG16 và ghép trực tiếp vào TensorBoard của Thành Danh:

- **Tỷ lệ chia dữ liệu:** Đã chuyển từ `90% / 10%` sang **`80% / 20%`** (`VAL_RATIO = 0.2`, `SEED = 42`) → **`40,000` Train / `10,000` Validation / `10,000` Test** (`0` mẫu rò rỉ dữ liệu).
- **Tiền xử lý:** `Resize((224, 224))` → `ToTensor()` → `Normalize` chuẩn ImageNet (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`), không dùng Data Augmentation.
- **Kiến trúc & chiến lược mở băng:** Khớp chính xác từng tham số với `build_model("densenet121")` của Hoài Nam (`TL: 10,250 / 6,964,106 = 0.15%`; `FT: 2,170,378 / 6,964,106 = 31.17%`).
- **Log TensorBoard (`src/densenet_trainer.py`):** Đã đồng bộ chính xác 4 tên tag (`Loss/Train`, `Loss/Validation`, `Accuracy/Train`, `Accuracy/Validation`) và thang đo Accuracy theo **`0–100%`**.
- **Lưu ý quan trọng về `BATCH_SIZE`:** Trong quá trình đồng bộ, mình **không sử dụng `BATCH_SIZE = 64`** như cấu hình mặc định trong `00_base_pipeline.ipynb`, mà **đổi trở lại `BATCH_SIZE = 32`** (`1,250` batch/epoch cho tập Train `40,000` ảnh) nhằm đảm bảo độ ổn định bộ nhớ VRAM khi huấn luyện DenseNet121 ở độ phân giải `224×224` trên GPU RTX 4060 Laptop 8GB (tránh rủi ro tràn bộ nhớ CUDA OOM ở giai đoạn Fine-tuning). Các thành viên tổng hợp (Thành Danh, Thành Lưu) cần lưu ý khác biệt nhỏ này khi so sánh tốc độ và số bước cập nhật trọng số mỗi epoch giữa các mô hình.

---

## 2. Tóm tắt Kiến trúc Mã nguồn & Kiểm thử tự động (`pytest`)

Toàn bộ mã nguồn được tổ chức theo cấu trúc module độc lập trong `src/` kèm bộ kiểm thử 5 nhóm (normal, invalid input, edge, failure, integration) trong `tests/`:

| Module | File mã nguồn & Unit test | Chức năng chính | Kết quả `pytest` |
| :--- | :--- | :--- | :---: |
| **Module 0** | `src/densenet_env.py`, `tests/test_densenet_env.py` | Cố định `seed=42`, nhận diện `cuda`/`cpu`, tạo thư mục dự án | `15 passed` |
| **Module 1** | `src/densenet_data.py`, `tests/test_densenet_data.py` | Tải CIFAR-10, `Resize(224, 224)`, Normalize ImageNet, chia tập không leakage | `40 passed` |
| **Module 2** | `src/densenet_model.py`, `tests/test_densenet_model.py` | Khởi tạo pre-trained `DenseNet121` (`IMAGENET1K_V1`), hỗ trợ TL/FT & thống kê tham số | `37 passed` |
| **Module 3** | `src/densenet_trainer.py`, `tests/test_densenet_trainer.py` | Vòng lặp Train/Val, giữ `BatchNorm2d` đóng băng ở `.eval()`, log TensorBoard (`0–100%`), lưu Best Model | `24 passed` |
| **Module 4** | `src/densenet_eval.py`, `tests/test_densenet_eval.py` | Nạp checkpoint an toàn, tính metrics Test Set, vẽ Confusion Matrix, xuất `top_errors` & JSON | `37 passed` |

- **Tổng kiểm thử:** **`153 passed`** khi chạy `python -m pytest -v`.
- **Notebook nộp bài:** `notebooks/03_densenet121.ipynb` gọi trực tiếp 5 module trên và đã chạy trọn vẹn trên full CIFAR-10 (`SUBSET_SIZE = None`).

---

## 3. Phân tích kiến trúc pre-trained `DenseNet121` (Phần 2)

- Tổng số tham số sau khi thay lớp `classifier` từ `1000` lớp ImageNet sang `10` lớp CIFAR-10: **`6,964,106`**.
- **Transfer Learning (`tl` — Baseline):** Đóng băng toàn bộ backbone `features`, chỉ huấn luyện `classifier` → **`10,250`** tham số trainable (**`0.15%`**), **`6,953,856`** tham số frozen (**`99.85%`**).
- **Fine-tuning (`ft`):** Đóng băng `conv0` → `transition3`, mở băng `features.denseblock4` (`2,158,080`), `features.norm5` (`2,048`) và `classifier` (`10,250`) → **`2,170,378`** tham số trainable (**`31.17%`**), **`4,793,728`** tham số frozen (**`68.83%`**).

---

## 4. Kết quả Huấn luyện & Đánh giá Test Set (Phần 5 & Phần 7)

Cấu hình chạy thật trên **RTX 4060 Laptop GPU (`cuda`)**: `SEED = 42`, `VAL_RATIO = 0.2` (`40,000` Train / `10,000` Val / `10,000` Test), `BATCH_SIZE = 32` (`1,250` batch Train/epoch), `epochs = 5`, `optimizer = Adam`, `frozen_bn_eval = True`, `TL lr = 1e-3`, `FT lr = 1e-4`.

### 4.1. Bảng so sánh tổng hợp TL vs FT (kèm thang `0–100%` cho Thành Lưu)

| Tiêu chí | Transfer Learning (`tl`) | Fine-tuning (`ft`) | Chênh lệch (`FT - TL`) |
| :--- | :---: | :---: | :---: |
| Tham số huấn luyện / Tổng | `10,250 / 6,964,106 (0.15%)` | `2,170,378 / 6,964,106 (31.17%)` | `+2,160,128 (+31.02%)` |
| Thời gian huấn luyện (giây) | `651.30` | `714.27` | `+62.97 (+9.67%)` |
| Best Epoch | `4` | `4` | — |
| Best Val Accuracy | `0.8937` (`89.37%`) | `0.9349` (`93.49%`) | `+0.0412` (`+4.12%`) |
| **Test Accuracy** | **`0.8918`** (`89.18%` — `8,918/10,000`) | **`0.9312`** (`93.12%` — `9,312/10,000`) | **`+0.0394` (`+3.94%`)** |
| Precision (macro) | `0.8922` (`89.22%`) | `0.9309` (`93.09%`) | `+0.0388` (`+3.88%`) |
| Recall (macro) | `0.8918` (`89.18%`) | `0.9312` (`93.12%`) | `+0.0394` (`+3.94%`) |
| **F1-score (macro)** | **`0.8911`** (`89.11%`) | **`0.9308`** (`93.08%`) | **`+0.0397` (`+3.97%`)** |
| F1-score (weighted) | `0.8911` (`89.11%`) | `0.9308` (`93.08%`) | `+0.0397` (`+3.97%`) |

### 4.2. Diễn biến huấn luyện từng Epoch — Fine-tuning (`ft`)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Ghi chú |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `0.4159` | `0.8746` (`87.46%`) | `0.2169` | `0.9274` (`92.74%`) | Khởi đầu tốt nhờ trọng số ImageNet |
| 2 | `0.1851` | `0.9403` (`94.03%`) | `0.1940` | `0.9338` (`93.38%`) | Val Loss đạt mức thấp nhất (`0.1940`) |
| 3 | `0.1066` | `0.9668` (`96.68%`) | `0.1964` | `0.9348` (`93.48%`) | Train Acc tiếp tục tăng, Val Loss nhích nhẹ |
| **4** | **`0.0582`** | **`0.9831` (`98.31%`)** | **`0.2019`** | **`0.9349` (`93.49%`)** | **Best Model được lưu (`Best Val Acc`)** |
| 5 | `0.0333` | `0.9913` (`99.13%`) | `0.2175` | `0.9338` (`93.38%`) | Dấu hiệu overfitting nhẹ (Val Loss tăng, Val Acc giảm) |

*(Ghi chú: Lịch sử chi tiết từng epoch của cả TL và FT đều được lưu đầy đủ trong `report/densenet121/densenet121_results.json` và trong TensorBoard logs `runs/densenet121_tl`, `runs/densenet121_ft`.)*

### 4.3. Phân tích lỗi (`top_errors` & Confusion Matrix)

- **Tổng số lỗi trên tập Test (`10,000` ảnh):** Giảm từ **`1,082`** ảnh sai (TL) xuống **`688`** ảnh sai (FT) — giảm **`394`** lỗi (**`-36.41%`**).
- **Các lớp đạt độ chính xác cao nhất ở FT:** `automobile` (`972/1000`, `97.2%`), `frog` (`971/1000`, `97.1%`), `ship` (`971/1000`, `97.1%`), `horse` (`954/1000`, `95.4%`), `truck` (`952/1000`, `95.2%`).
- **Các lớp khó nhất ở FT:** `cat` (`812/1000`, `81.2%`), `dog` (`896/1000`, `89.6%`), `bird` (`910/1000`, `91.0%`).
- **Top 5 cặp lớp nhầm lẫn nhiều nhất — Transfer Learning (`tl`):**
  1. `cat → dog`: `104` ca (`10.40%` lớp thật)
  2. `dog → cat`: `71` ca (`7.10%`)
  3. `deer → horse`: `59` ca (`5.90%`)
  4. `bird → deer`: `46` ca (`4.60%`)
  5. `bird → frog`: `45` ca (`4.50%`)
- **Top 5 cặp lớp nhầm lẫn nhiều nhất — Fine-tuning (`ft`):**
  1. `cat → dog`: `80` ca (`8.00%`, giảm `24` ca so với TL)
  2. `dog → cat`: `57` ca (`5.70%`, giảm `14` ca so với TL)
  3. `truck → automobile`: `33` ca (`3.30%`, giảm nhẹ từ `36` ca ở TL)
  4. `cat → deer`: `27` ca (`2.70%`)
  5. `cat → horse`: `27` ca (`2.70%`)
- **Nhận xét tổng quát hóa & Overfitting:**
  - Fine-tuning vượt trội TL (`+3.94%` Test Accuracy, `+3.97%` F1 macro) trong khi chỉ tốn thêm `62.97s` (`+9.67%`).
  - Ở FT, từ epoch 3 đến epoch 5, `Train Acc` tăng tới `99.13%` (`Train Loss` giảm còn `0.0333`) nhưng `Val Loss` tăng dần từ `0.1940` (epoch 2) lên `0.2175` (epoch 5) và `Val Acc` chững lại ở đỉnh `93.49%` (epoch 4) rồi giảm về `93.38%` (epoch 5). Điều này cho thấy mô hình bắt đầu **overfitting nhẹ** sau epoch 4 và cơ chế lưu **Best Model theo `val_acc`** phát huy hiệu quả rõ rệt (`Best Val Acc = 93.49%`, `Test Acc = 93.12%`).
  - Nguồn lỗi lớn nhất vẫn là cặp `cat ↔ dog` cùng nhóm động vật 4 chân (`cat`, `dog`, `deer`, `horse`) do ảnh gốc CIFAR-10 chỉ `32×32` bị mờ chi tiết khi phóng lên `224×224` và pipeline chưa áp dụng Data Augmentation.

---

## 5. Danh sách sản phẩm bàn giao & Phối hợp với nhóm

- **Đã hoàn tất trong nhánh `feat/densenet121`:**
  - Mã nguồn & kiểm thử: `src/densenet_{env,data,model,trainer,eval}.py`, `tests/test_densenet_*.py` (`153 passed`).
  - Notebook chính thức: `notebooks/03_densenet121.ipynb`.
  - Thư mục báo cáo cá nhân `report/densenet121/`: `report-duonggiabao.md`, `densenet121_results.json`, 5 ảnh biểu đồ (`densenet121_learning_curves.png`, `densenet121_{tl|ft}_cm.png`, `densenet121_{tl|ft}_cm_norm.png`), và `AI_USAGE_densenet121.md`.
  - Log TensorBoard chuẩn hóa (`Loss/Train`, `Loss/Validation`, `Accuracy/Train`, `Accuracy/Validation` theo `0–100%`): `runs/densenet121_tl/` và `runs/densenet121_ft/`.
- **Phần cần phối hợp bàn giao:**
  - **Hoài Nam (Leader — `#1`):** Mở Pull Request `base: main ← compare: feat/densenet121` (`Closes #4`) để Leader review và merge vào `main`.
  - **Thành Danh (`#5` — Phần 6):** Kéo 2 thư mục `runs/densenet121_tl/` và `runs/densenet121_ft/` để vẽ TensorBoard so sánh 3 mô hình (nhắn hỏi thêm nếu Thành Danh cần bổ sung `Graphs`/`Images`).
  - **Thành Lưu (`#6` — Phần 7, 8):** Dùng `report/densenet121/densenet121_results.json`, bảng số liệu ở Mục 4.1 (đã có sẵn đơn vị `%`) và bộ ảnh Confusion Matrix để tổng hợp so sánh với ResNet18 và VGG16.
- **Phần còn thiếu (thuộc trách nhiệm thành viên khác):** Kết quả ResNet18 (Tiến Lợi), VGG16 (thành viên phụ trách VGG16), tổng hợp TensorBoard chung (`04_tensorboard.ipynb` — Thành Danh), so sánh liên mô hình & kết luận chung (`05_evaluation_conclusion.ipynb` — Thành Lưu).

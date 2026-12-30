# AI Usage Disclosure — Prac2-DeepLearning-UTH-CIFAR10 (DenseNet121)

## Tools used
- Google Gemini

## Main purposes
- Hỗ trợ phân tích thiết kế, triển khai từng module, debug có hệ thống và review code.

## Student contributions
- Xác định yêu cầu, kiểm tra và chỉnh sửa toàn bộ mã nguồn, chạy kiểm thử thực tế và quản lý Git.

## Important AI-generated components & Log

### Phiên 1 (2026-12-30 21:05) — Module chung
- **Tools used:** Google Gemini
- **Prompt purpose:** **Main purposes:** Lập kế hoạch (`DEFINE`/`DESIGN`), triển khai code theo từng module nhỏ độc lập kèm unit test (`pytest`), gỡ lỗi cấu hình môi trường/notebook, và hỗ trợ định dạng bảng nhận xét từ số liệu chạy thật. - **Student contributions:** Thiết lập môi trường `.venv` + PyTorch CUDA cho RTX 4060, quản lý nhánh Git `feat/densenet121` theo từng atomic commit, tạo/lưu và kiểm thử thực tế toàn bộ module, tự chạy huấn luyện full CIFAR-10 và đối chiếu kết quả trước khi viết kết luận. - **Important AI-generated components:**   1. `src/densenet_env.py` & `tests/test_densenet_env.py` (commit `1c2188a`, `15 passed`).   2. `src/densenet_data.py` & `tests/test_densenet_data.py` (commit `8515385`, `40 passed`).   3. `src/densenet_model.py` & `tests/test_densenet_model.py` (commit `23a4710`, `37 passed`).   4. `src/densenet_trainer.py` & `tests/test_densenet_trainer.py` (commit `08cf3b5`, `24 passed`).   5. `src/densenet_eval.py` & `tests/test_densenet_eval.py` (commit `55e8817`, `37 passed`).   6. `notebooks/03_densenet121.ipynb` (khung 18 cell + bản sửa lỗi `v2`). - **Prompt purpose:** `[DEFINE - PLAN]`, `[DESIGN - PLAN]`, `[IMPLEMENT]` từng module riêng biệt và kiểm tra/gỡ lỗi `03_densenet121.ipynb`.
- **Student modifications:** Chuyển môi trường sang PyTorch `2.11.0+cu128` trên RTX 4060 Laptop GPU, cấu hình Git identity, sửa lỗi chú thích kiểu `SUBSET_SIZE` trong notebook, thay bản `03_densenet121-v2.ipynb`, chạy full CIFAR-10 và điền nhận xét đường cong học tập từ biểu đồ thực tế.
- **Validation method:** Chạy unit test cho cả 5 module bằng `pytest` (tổng 153 test cases đã pass riêng lẻ; xác nhận lại toàn bộ bằng `python -m pytest -v`), chạy notebook full CIFAR-10 (`Train: 45,000 | Val: 5,000 | Test: 10,000`, `0` leakage), đối chiếu Confusion Matrix raw/normalized với `Test Accuracy` (`TL: 0.8928`, `FT: 0.9369`) và xác minh `report/densenet121_results.json`.

### Phiên 2 (2026-12-30 19:54) — IMPLEMENT / 2. Code 1 Module
- **Tools used:** Google Gemini
- **Prompt purpose:** [IMPLEMENT] notebooks/03_densenet121.ipynb
- **Student modifications:** Đã tự đọc hiểu và kiểm tra lại
- **Validation method:** Chạy thử & kiểm tra theo tiêu chí bước

### Phiên 3 (2026-12-30 19:51) — src/densenet_eval.py
- **Tools used:** Google Gemini
- **Prompt purpose:** **Main purposes:** Xây dựng module tải Best Model an toàn, đánh giá tập Test (Accuracy, Precision, Recall, F1, Confusion Matrix), phân tích lỗi sai (`top_errors`) và xuất kết quả JSON. - **Student contributions:** Tạo file trên VS Code Windows, tự chạy bộ unit test offline và smoke test end-to-end với checkpoint `smoke_tl_best.pth` trên GPU RTX 4060. - **Important AI-generated components:** `src/densenet_eval.py` (`load_best_checkpoint`, `evaluate_test_set`, `plot_confusion_matrix`, `export_metrics`) và `tests/test_densenet_eval.py`. - **Prompt purpose:** `[IMPLEMENT]` Sinh Module 4 kèm kiểm tra đầu vào/đầu ra, backend Agg, error analysis và 5 nhóm unit test offline.
- **Student modifications:** Xác minh thực tế việc sinh `report/smoke_cm.png` và `report/smoke_results.json` từ checkpoint smoke test.
- **Validation method:** Chạy `python -m pytest tests/test_densenet_eval.py -v` (`37 passed in 28.71s`) và smoke test `subset_size=128` (`Acc: 0.2656`, `F1 macro: 0.2319`, `Top errors: 5`, lưu `smoke_cm.png` và `smoke_results.json`).

### Phiên 4 (2026-12-30 19:46) — IMPLEMENT / 2. Code 1 Module
- **Tools used:** Google Gemini
- **Prompt purpose:** [IMPLEMENT] src/densenet_eval.py
- **Student modifications:** Đã tự đọc hiểu và kiểm tra lại
- **Validation method:** Chạy thử & kiểm tra theo tiêu chí bước

### Phiên 5 (2026-12-30 19:45) — src/densenet_trainer.py
- **Tools used:** Google Gemini
- **Prompt purpose:** **Main purposes:** Xây dựng vòng lặp huấn luyện/đánh giá PyTorch, khóa `BatchNorm2d` đóng băng, ghi log TensorBoard (`SummaryWriter`) và lưu Best Model (`.pth`). - **Student contributions:** Tạo file trên VS Code Windows, tự chạy bộ unit test và smoke test end-to-end với CIFAR-10 thật + DenseNet121 `pretrained=True` trên GPU RTX 4060. - **Important AI-generated components:** `src/densenet_trainer.py` (`train_one_epoch`, `evaluate_epoch`, `fit_model`) và `tests/test_densenet_trainer.py`. - **Prompt purpose:** `[IMPLEMENT]` Sinh Module 3 kèm error handling, kiểm soát TensorBoard/checkpoint/frozen BN và 5 nhóm unit test offline.
- **Student modifications:** Chạy xác minh thực tế smoke test `subset_size=128` và kiểm tra file checkpoint đã sinh tại `checkpoints/smoke_tl_best.pth`.
- **Validation method:** Chạy `python -m pytest tests/test_densenet_trainer.py -v` (`24 passed in 4.73s`) và smoke test `epochs=1` (`train_loss: 2.2670`, `train_acc: 0.1043`, `val_loss: 2.2288`, `val_acc: 0.0`, lưu thành công `smoke_tl_best.pth`).

### Phiên 6 (2026-12-30 19:41) — IMPLEMENT / 2. Code 1 Module
- **Tools used:** Google Gemini
- **Prompt purpose:** [IMPLEMENT] src/densenet_trainer.py
- **Student modifications:** Đã tự đọc hiểu và kiểm tra lại
- **Validation method:** Chạy thử & kiểm tra theo tiêu chí bước

### Phiên 7 (2026-12-30 19:39) — src/densenet_model.py
- **Tools used:** Google Gemini
- **Prompt purpose:** **Main purposes:** Xây dựng hàm khởi tạo pre-trained DenseNet121 cho 2 chiến lược Transfer Learning (`tl`) và Fine-tuning (`ft`), kèm hàm thống kê tham số từng khối. - **Student contributions:** Tạo file trên VS Code Windows, tự chạy bộ unit test offline và smoke test tải trọng số thật trên GPU RTX 4060, đối chiếu tỷ lệ tham số trainable giữa TL và FT. - **Important AI-generated components:** `src/densenet_model.py` (`build_densenet121`, `summarize_model`) và `tests/test_densenet_model.py`. - **Prompt purpose:** `[IMPLEMENT]` Sinh Module 2 kèm validate tham số, kiểm tra `requires_grad`/gradient và 5 nhóm unit test offline.
- **Student modifications:** Xác nhận thực tế số tham số TL (`10250 / 6964106`, `0.15%`) và FT (`2170378 / 6964106`, `31.17%`) trên thiết bị `cuda`.
- **Validation method:** Chạy `python -m pytest tests/test_densenet_model.py -v` (`37 passed in 4.69s`) và smoke test `pretrained=True` cho cả hai chế độ `tl` và `ft`.

### Phiên 8 (2026-12-30 19:35) — IMPLEMENT / 2. Code 1 Module
- **Tools used:** Google Gemini
- **Prompt purpose:** [IMPLEMENT] src/densenet_model.py
- **Student modifications:** Đã tự đọc hiểu và kiểm tra lại
- **Validation method:** Chạy thử & kiểm tra theo tiêu chí bước

### Phiên 9 (2026-12-30 19:32) — src/densenet_data.py
- **Tools used:** Google Gemini
- **Prompt purpose:** - **Main purposes:** Xây dựng pipeline tải và tiền xử lý CIFAR-10 độc lập (Resize 224x224, Normalize ImageNet) kèm kiểm tra không rò rỉ dữ liệu. - **Student contributions:** Tạo file trên VS Code Windows, tự chạy bộ unit test và smoke test tải dữ liệu CIFAR-10 thật, kiểm soát ranh giới tách module để dễ đồng bộ với nhóm. - **Important AI-generated components:** `src/densenet_data.py` (`build_transforms`, `split_indices`, `get_cifar10_loaders`) và `tests/test_densenet_data.py`. - **Prompt purpose:** `[IMPLEMENT]` Sinh Module 1 kèm validate tham số, kiểm tra data leakage và 5 nhóm unit test dùng dữ liệu giả lập.
- **Student modifications:** Đối chiếu kết quả shape/range của CIFAR-10 thật sau khi tải vào `data/`.
- **Validation method:** Chạy `python -m pytest tests/test_densenet_data.py -v` (`40 passed in 4.62s`) và chạy smoke test `subset_size=128` (`Classes: 10`, `Sizes (tr/va/te): 115 13 128`, `Batch: torch.Size([32, 3, 224, 224])`, `Range: -2.12 2.64`).

### Phiên 10 (2026-12-30 19:25) — IMPLEMENT / 2. Code 1 Module
- **Tools used:** Google Gemini
- **Prompt purpose:** [IMPLEMENT] src/densenet_data.py
- **Student modifications:** Đã tự đọc hiểu và kiểm tra lại
- **Validation method:** Chạy thử & kiểm tra theo tiêu chí bước

### Phiên 11 (2026-12-30 19:20) — Module chung
- **Tools used:** Google Gemini
- **Prompt purpose:** ### Module 0 — src/densenet_env.py - **Tools used:** Google Gemini - **Main purposes:** Thiết lập môi trường PyTorch (CUDA/CPU), cố định seed và tạo cấu trúc thư mục dự án. - **Student contributions:** Cài đặt `.venv`, chuyển nhánh Git `feat/densenet121`, cấu hình PyTorch CUDA cho RTX 4060, tạo file và tự chạy kiểm thử thực tế. - **Important AI-generated components:** `src/densenet_env.py` (`set_seed`, `get_device`, `setup_environment`) và `tests/test_densenet_env.py`. - **Prompt purpose:** `[IMPLEMENT]` Sinh Module 0 kèm error handling và 5 nhóm unit test. - **Student modifications:** Xử lý lưu file trên VS Code Windows và kiểm tra lại đường dẫn thư mục dự án. - **Validation method:** Chạy `python -m pytest tests/test_densenet_env.py -v` (`15 passed in 6.86s`) và xác nhận `device(type='cuda')` bằng lệnh `python -c`.
- **Student modifications:** Đã kiểm tra và chỉnh sửa theo bài toán
- **Validation method:** Đã chạy thử và kiểm chứng kết quả

### Phiên 12 (2026-12-30 19:08) — IMPLEMENT / 2. Code 1 Module
- **Tools used:** Google Gemini
- **Prompt purpose:** [IMPLEMENT] src/densenet_env.py
- **Student modifications:** Đã tự đọc hiểu và kiểm tra lại
- **Validation method:** Chạy thử & kiểm tra theo tiêu chí bước

### Phiên 13 (2026-12-30 19:00) — DESIGN / 1. Kiến trúc & Thư mục
- **Tools used:** Google Gemini
- **Prompt purpose:** [DESIGN - PLAN] Dự án Prac2-DeepLearning-UTH-CIFAR10 (Issue #4 - DenseNet121). Chạy trên VS Code Windows (.venv, RTX 4060 8GB CUDA / CPU
- **Student modifications:** Đã tự đọc hiểu và kiểm tra lại
- **Validation method:** Chạy thử & kiểm tra theo tiêu chí bước

### Phiên 14 (2026-12-30 18:55) — DEFINE / 1. Chốt 7 mục DEFINE
- **Tools used:** Google Gemini
- **Prompt purpose:** [DEFINE - PLAN] Phân tích kiến trúc pre-trained DenseNet121, huấn luyện phân loại 10 lớp ảnh CIFAR-10 theo 2 chiến lược Transfer Learnin
- **Student modifications:** Đã tự đọc hiểu và kiểm tra lại
- **Validation method:** Chạy thử & kiểm tra theo tiêu chí bước
# Practice 2 – Hands-on Practice with Pre-trained Neural Network Architectures (CIFAR-10)

> **Môn học:** Deep Learning – Chapter 3: Training Deep Neural Networks (Trang 23–24)  
> **Trường:** Đại học Giao thông Vận tải TP.HCM (UTH)  
> **Dataset:** CIFAR-10 (10 lớp) | **Kiến trúc:** ResNet18, VGG16, DenseNet121  

---

## 1. Mục tiêu bài thực hành
1. Tải và phân tích các mô hình **Pre-trained Models** (`ResNet18`, `VGG16`, `DenseNet121`) từ `torchvision.models`.
2. Tiền xử lý dữ liệu **CIFAR-10** (`Resize 224x224`, `Normalize` chuẩn ImageNet) và chia tách **Train / Validation / Test**.
3. Phân biệt và thực hành **Transfer Learning** (freeze backbone) vs. **Fine-tuning** (unfreeze block cuối).
4. Huấn luyện mô hình bằng PyTorch (`CrossEntropyLoss`, `Adam`/`SGD`), thử nghiệm **Hyperparameter** (`lr`, `batch_size`) và lưu Best Model.
5. Theo dõi quá trình huấn luyện bằng **TensorBoard (`SummaryWriter`)**.
6. Đánh giá và so sánh hiệu suất 3 kiến trúc trên Test Set (`Accuracy`, `Precision`, `Recall`, `F1-score`, `Confusion Matrix`) và viết Kết luận trong Notebook.

---

## 2. Cấu trúc thư mục
```text
Prac2-DeepLearning-UTH-CIFAR10/
├── .gitignore
├── README.md
├── requirements.txt
└── notebooks/
    ├── 00_base_pipeline.ipynb         # Hoài Nam: Phần 1, 3, 4 (Môi trường, CIFAR-10, build_model)
    ├── 01_resnet18_experiments.ipynb  # Tiến Lợi: Phần 2, 5 (ResNet18, Hyperparameter, TL vs. FT)
    ├── 02_vgg16.ipynb                 # Minh Huy: Phần 2, 5, 7 (VGG16 TL & FT + Test Set)
    ├── 03_densenet121.ipynb           # Dương Bảo: Phần 2, 5, 7 (DenseNet121 TL & FT + Test Set)
    ├── 04_tensorboard.ipynb           # Thành Danh: Phần 6 (TensorBoard Scalars, Graphs, Images)
    └── 05_evaluation_conclusion.ipynb # Thành Lưu: Phần 7, 8 (So sánh 3 mô hình & Kết luận)
```

> **Lưu ý:** Thư mục `data/` (CIFAR-10), `checkpoints/` (`*.pth`) và `venv/` đã được đưa vào `.gitignore` để không vượt quá giới hạn dung lượng 100 MB của GitHub.

---

## 3. Phân công công việc nhóm (6 thành viên — 100% thực hành code & phân tích trong Notebook)

| STT | Thành viên | GitHub | Phần phụ trách | Nhiệm vụ cụ thể | Issue |
| :-: | :--- | :--- | :--- | :--- | :-: |
| **1** | **Hoài Nam** *(Leader)* | `@hoainam19042006` | Phần 1, 3, 4 | Setup môi trường, tiền xử lý CIFAR-10 (`seed=42`), hàm `build_model` (TL & FT), review PR & ghép bài | `#1` |
| **2** | **Tiến Lợi** | `@TienLoi2006` | Phần 2, 5 (ResNet18) | Phân tích ResNet18; thực nghiệm Hyperparameter (`Adam`/`SGD`, `lr`, `bs`) & so sánh TL vs. FT (`layer4`) | `#2` |
| **3** | **Minh Huy** | `@huynm8926-arch` | Phần 2, 5, 7 (VGG16) | Phân tích VGG16; huấn luyện VGG16 (TL & FT `features[24:]`), đánh giá Test Set & Confusion Matrix | `#3` |
| **4** | **Dương Bảo** | `@duonggiabao296-wq` | Phần 2, 5, 7 (DenseNet121) | Phân tích DenseNet121; huấn luyện DenseNet121 (TL & FT `denseblock4`), đánh giá Test Set & Confusion Matrix | `#4` |
| **5** | **Thành Danh** | *Cập nhật sau* | Phần 6 (TensorBoard) | Cấu hình `SummaryWriter`, gom log `runs/` chạy TensorBoard tổng hợp (`Scalars`, `Graphs`, `Images`), phân tích Overfitting | `#5` |
| **6** | **Thành Lưu** | *Cập nhật sau* | Phần 7, 8 (Đánh giá & Kết luận) | Lập bảng & biểu đồ so sánh 3 mô hình trên Test Set, phân tích Confusion Matrix & viết Phần 8 Kết luận trong Notebook | `#6` |

---

## 4. Quy trình làm việc với Git (cho từng thành viên)
```bash
# 1. Clone repo về máy
git clone https://github.com/hoainam19042006/Prac2-DeepLearning-UTH-CIFAR10.git
cd Prac2-DeepLearning-UTH-CIFAR10

# 2. Cập nhật main mới nhất và tạo nhánh riêng
git checkout main
git pull origin main
git checkout -b feat/<ten-phan-viec>   # VD: feat/resnet18, feat/vgg16, feat/densenet121, feat/tensorboard, feat/eval-conclusion

# 3. Lưu file notebook của mình rồi commit & push
git add .
git commit -m "Hoan thanh phan <ten-phan-viec>"
git push -u origin feat/<ten-phan-viec>
```
Sau đó mở GitHub $ightarrow$ bấm **Compare & pull request** $ightarrow$ ghi `Closes #<số-issue>` trong mô tả PR để Leader (`@hoainam19042006`) kiểm tra và Merge.

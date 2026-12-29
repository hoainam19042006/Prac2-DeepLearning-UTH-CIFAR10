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
6. Đánh giá và so sánh hiệu suất 3 kiến trúc trên Test Set (`Accuracy`, `Precision`, `Recall`, `F1-score`, `Confusion Matrix`).

---

## 2. Cấu trúc thư mục
```text
Prac2-DeepLearning-UTH-CIFAR10/
├── .gitignore
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 00_base_pipeline.ipynb # Hoài Nam: Khung chuẩn (Phần 1, 3, 4 + hàm train/eval)
│   ├── 01_resnet18.ipynb      # Tiến Lợi: ResNet18 + Hyperparameter + Fine-tuning
│   ├── 02_vgg16.ipynb         # Minh Huy: VGG16
│   ├── 03_densenet121.ipynb   # Dương Bảo: DenseNet121
│   └── 04_tensorboard_eval.ipynb # Thành Danh: TensorBoard & So sánh tổng hợp 3 mô hình
└── report/                    # Thành Lưu: Báo cáo Word/PDF, Slide thuyết trình, hình biểu đồ
```

> **Lưu ý:** Thư mục `data/` (CIFAR-10), `checkpoints/` (`*.pth`) và `venv/` đã được đưa vào `.gitignore` để không vượt quá giới hạn dung lượng 100 MB của GitHub.

---

## 3. Phân công công việc nhóm (6 thành viên)

| STT | Thành viên | GitHub | Vai trò | Nhiệm vụ chính | Issue |
| :-: | :--- | :--- | :--- | :--- | :-: |
| **1** | **Hoài Nam** *(Leader)* | `@hoainam19042006` | Data & Pipeline | Phần 1, 3, 4: Môi trường, CIFAR-10 (`seed=42`), hàm `build_model`, quản lý Repo & review PR | `#1` |
| **2** | **Tiến Lợi** | `@TienLoi2006` | ResNet18 & Hyperparam | Phần 2, 5, 7 (ResNet18): Kiến trúc, `Adam`/`SGD`, `lr`/`bs`, Transfer Learning vs. Fine-tuning | `#2` |
| **3** | **Minh Huy** | `@huynm8926-arch` | VGG16 | Phần 2, 5, 7 (VGG16): Kiến trúc, huấn luyện, đánh giá Test Set & Confusion Matrix | `#3` |
| **4** | **Dương Bảo** | `@duonggiabao296-wq` | DenseNet121 | Phần 2, 5, 7 (DenseNet121): Kiến trúc, huấn luyện, đánh giá Test Set & Confusion Matrix | `#4` |
| **5** | **Thành Danh** | *Cập nhật sau* | TensorBoard & Evaluation | Phần 6, 7: Gom log `runs/` chạy TensorBoard tổng hợp, lập bảng so sánh & phân tích sâu 3 mô hình | `#5` |
| **6** | **Thành Lưu** | *Cập nhật sau* | Kết luận, Báo cáo & Slide | Phần 8: Viết Kết luận tổng thể, biên tập Báo cáo Word/PDF và thiết kế Slide thuyết trình | `#6` |

---

## 4. Quy trình làm việc với Git (cho từng thành viên)
```bash
# 1. Clone repo về máy
git clone https://github.com/hoainam19042006/Prac2-DeepLearning-UTH-CIFAR10.git
cd Prac2-DeepLearning-UTH-CIFAR10

# 2. Cập nhật main mới nhất và tạo nhánh riêng
git checkout main
git pull origin main
git checkout -b feat/<ten-phan-viec>   # VD: feat/resnet18, feat/vgg16, feat/densenet121, feat/tensorboard, feat/report

# 3. Lưu file của mình rồi commit & push
git add .
git commit -m "Hoan thanh phan <ten-phan-viec>"
git push -u origin feat/<ten-phan-viec>
```
Sau đó mở GitHub $ightarrow$ bấm **Compare & pull request** $ightarrow$ ghi `Closes #<số-issue>` trong mô tả PR để Leader (`@hoainam19042006`) kiểm tra và Merge.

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
│   └── lab2.ipynb            # Notebook khung chuẩn đầy đủ 8 phần
└── report/                   # Báo cáo Word/PDF, Slide thuyết trình, hình ảnh TensorBoard
```

> **Lưu ý:** Thư mục `data/` (CIFAR-10), `checkpoints/` (`*.pth`) và `venv/` đã được đưa vào `.gitignore` để không vượt quá giới hạn dung lượng 100 MB của GitHub. Khi chạy notebook, PyTorch sẽ tự động tải CIFAR-10.

---

## 3. Phân công công việc nhóm (5 thành viên)

| Thành viên | GitHub | Vai trò | Nhiệm vụ chính | Issue |
| :--- | :--- | :--- | :--- | :---: |
| **TV 1** *(Nhóm trưởng)* | `@hoainam19042006` | Data & Pipeline | Phần 1, 3, 4: Môi trường, CIFAR-10 (`seed=42`), hàm `build_model` & ghép bài | `#1` |
| **TV 2** | *TBD* | ResNet18 & Hyperparam | Phần 2, 5, 7 (ResNet18): Kiến trúc, `Adam`/`SGD`, `lr`/`bs`, Transfer Learning vs. Fine-tuning | `#2` |
| **TV 3** | *TBD* | VGG16 | Phần 2, 5, 7 (VGG16): Kiến trúc, huấn luyện, đánh giá Test Set & Confusion Matrix | `#3` |
| **TV 4** | *TBD* | DenseNet121 | Phần 2, 5, 7 (DenseNet121): Kiến trúc, huấn luyện, đánh giá Test Set & Confusion Matrix | `#4` |
| **TV 5** | *TBD* | TensorBoard & Báo cáo | Phần 6, 7, 8: TensorBoard tổng hợp, bảng so sánh 3 mô hình, Kết luận, Word & Slide | `#5` |

---

## 4. Quy trình làm việc với Git (cho từng thành viên)
```bash
# 1. Clone repo về máy
git clone https://github.com/hoainam19042006/Prac2-DeepLearning-UTH-CIFAR10.git
cd Prac2-DeepLearning-UTH-CIFAR10

# 2. Tạo nhánh riêng cho phần việc của mình (tránh sửa trực tiếp lên main)
git checkout -b feat/<ten-phan-viec>   # VD: feat/resnet18, feat/vgg16, feat/densenet121, feat/report

# 3. Lưu file mới của mình (VD: notebooks/01_resnet18.ipynb) rồi commit & push
git add .
git commit -m "Hoan thanh phan <ten-phan-viec>"
git push -u origin feat/<ten-phan-viec>
```
Sau đó mở GitHub $ightarrow$ bấm **Compare & pull request** $ightarrow$ ghi `Closes #<số-issue>` trong mô tả PR để nhóm trưởng kiểm tra và Merge.

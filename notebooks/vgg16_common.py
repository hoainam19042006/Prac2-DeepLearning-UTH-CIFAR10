# Minh Huy - Issue #3: VGG16
# Cac ham dung chung cho phan phan tich, huan luyen va danh gia.

import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 42
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def output_dirs(quick=False):
    name = "vgg16_quick" if quick else "vgg16"
    paths = [ROOT / folder / name for folder in ("checkpoints", "report", "runs")]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    return paths


def prepare_data():
    """Doc nhan va tim anh tu file train.7z cua Kaggle."""
    csv_path = DATA / "trainLabels.csv"
    archive = DATA / "train.7z"
    image_dir = DATA / "train"

    if not csv_path.is_file():
        raise FileNotFoundError("Hay dat trainLabels.csv vao: " + str(DATA))

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = [(int(row["id"]), row["label"].strip())
                for row in csv.DictReader(f)]

    ids = [i for i, _ in rows]
    if len(rows) != 50000 or set(ids) != set(range(1, 50001)):
        raise ValueError("trainLabels.csv phai co 50000 ID khong trung, tu 1 den 50000.")
    if set(label for _, label in rows) != set(CLASSES):
        raise ValueError("Danh sach nhan khong dung 10 lop CIFAR-10.")

    # Kiem tra anh. Giai nen tu dong neu chua co du anh.
    if not all((image_dir / f"{i}.png").is_file() for i in ids):
        if not archive.is_file():
            raise FileNotFoundError("Hay dat train.7z vao: " + str(DATA))
        import py7zr

        print("Dang giai nen train.7z ...", flush=True)
        with py7zr.SevenZipFile(archive, mode="r") as z:
            names = {n.replace("\\", "/").rstrip("/") for n in z.getnames()}
            expected = {f"train/{i}.png" for i in ids}
            if names - expected - {"train"} or not expected.issubset(names):
                raise ValueError("File nen khong dung cau truc train/1.png ... train/50000.png.")
            z.extractall(path=DATA)

    if not all((image_dir / f"{i}.png").is_file() for i in ids):
        raise FileNotFoundError("Chua co du 50000 anh sau khi giai nen.")

    # Thu tu ID co dinh de ca nhom co the tai lap cach chia.
    rows.sort(key=lambda row: row[0])
    return rows


def split_data(rows, quick=False):
    # 80% train, 10% validation, 10% test; chia phan tang.
    train_rows, remaining = train_test_split(
        rows, test_size=0.2, random_state=SEED,
        stratify=[label for _, label in rows]
    )
    val_rows, test_rows = train_test_split(
        remaining, test_size=0.5, random_state=SEED,
        stratify=[label for _, label in remaining]
    )

    # Quick chi dung de kiem tra chuong trinh, khong lay diem bao cao.
    if quick:
        def subset(items, count):
            part, _ = train_test_split(
                items, train_size=count, random_state=SEED,
                stratify=[label for _, label in items]
            )
            return part
        train_rows = subset(train_rows, 200)
        val_rows = subset(val_rows, 100)
        test_rows = subset(test_rows, 100)

    return train_rows, val_rows, test_rows


def save_split(path, splits):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "split"])
        for name, rows in zip(("train", "validation", "test"), splits):
            for image_id, label in rows:
                writer.writerow([image_id, label, name])


# Chuan hoa theo ImageNet vi VGG16 da duoc pre-train tren ImageNet.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


class CIFAR10Kaggle(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image_id, label = self.rows[index]
        path = DATA / "train" / f"{image_id}.png"
        with Image.open(path) as image:
            image = transform(image.convert("RGB"))
        return image, CLASSES.index(label)


def make_loader(rows, batch_size, shuffle=False):
    return DataLoader(
        CIFAR10Kaggle(rows), batch_size=batch_size, shuffle=shuffle,
        num_workers=0, pin_memory=(DEVICE.type == "cuda"),
        generator=torch.Generator().manual_seed(SEED)
    )


def build_model(pretrained=True):
    weights = models.VGG16_Weights.DEFAULT if pretrained else None
    model = models.vgg16(weights=weights)

    # TL: dong bang tat ca cac lop cu, chi hoc lop phan loai moi.
    for param in model.parameters():
        param.requires_grad = False
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, len(CLASSES))
    return model


def enable_fine_tuning(model):
    # Block 5 bat dau tai feature index 24 cua torchvision VGG16.
    for param in model.features[24:].parameters():
        param.requires_grad = True
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

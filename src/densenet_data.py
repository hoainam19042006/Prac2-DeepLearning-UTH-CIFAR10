"""Module 1: Pipeline dữ liệu CIFAR-10 độc lập (Resize 224x224, ImageNet Normalize).

Tách riêng khỏi model/trainer để sau này có thể đối chiếu hoặc thay thế trực tiếp
bằng pipeline chung trong 00_base_pipeline.ipynb của Leader (Hoài Nam).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
IMAGE_SIZE: int = 224
NUM_CLASSES: int = 10


def _validate_int(value: object, name: str, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} phải là số nguyên (int), nhận được: {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} phải >= {min_value}, nhận được: {value}")
    return value


def _validate_val_ratio(val_ratio: object) -> float:
    if isinstance(val_ratio, bool) or not isinstance(val_ratio, (int, float)):
        raise TypeError(
            f"val_ratio phải là số thực (float), nhận được: {type(val_ratio).__name__}"
        )
    ratio = float(val_ratio)
    if not math.isfinite(ratio) or not (0.0 < ratio < 1.0):
        raise ValueError(f"val_ratio phải nằm trong khoảng (0, 1), nhận được: {val_ratio}")
    return ratio


def _validate_data_dir(data_dir: object) -> Path:
    if data_dir is None or (isinstance(data_dir, str) and not data_dir.strip()):
        raise ValueError("data_dir không được rỗng hoặc None.")
    if not isinstance(data_dir, (str, Path)):
        raise TypeError(
            f"data_dir phải là str hoặc Path, nhận được: {type(data_dir).__name__}"
        )
    root = Path(data_dir).resolve()
    if root.exists() and root.is_file():
        raise NotADirectoryError(
            f"data_dir đang trỏ tới một file, không phải thư mục: {root}"
        )
    root.mkdir(parents=True, exist_ok=True)
    return root


def build_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Tạo chuỗi tiền xử lý chuẩn ImageNet cho DenseNet121."""
    size = _validate_int(image_size, "image_size", min_value=1)
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def split_indices(
    total_size: int,
    val_ratio: float,
    seed: int,
    subset_size: int | None = None,
) -> tuple[list[int], list[int]]:
    """Chia chỉ số Train/Val không giao nhau, tái lập được theo seed."""
    total = _validate_int(total_size, "total_size", min_value=2)
    ratio = _validate_val_ratio(val_ratio)
    validated_seed = _validate_int(seed, "seed", min_value=0)

    if subset_size is not None:
        used_size = _validate_int(subset_size, "subset_size", min_value=2)
        if used_size > total:
            raise ValueError(
                f"subset_size ({used_size}) vượt quá tổng số mẫu ({total})."
            )
    else:
        used_size = total

    generator = torch.Generator().manual_seed(validated_seed)
    shuffled = torch.randperm(total, generator=generator)[:used_size].tolist()

    val_size = max(1, round(used_size * ratio))
    if val_size >= used_size:
        val_size = used_size - 1
    train_size = used_size - val_size

    train_indices = shuffled[:train_size]
    val_indices = shuffled[train_size:]
    return train_indices, val_indices


def get_cifar10_loaders(
    data_dir: str | Path = "data",
    batch_size: int = 32,
    val_ratio: float = 0.1,
    seed: int = 42,
    subset_size: int | None = None,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Tải CIFAR-10 và trả về (train_loader, val_loader, test_loader, class_names).

    Args:
        data_dir: Thư mục lưu/tải CIFAR-10.
        batch_size: Kích thước mỗi batch (> 0).
        val_ratio: Tỷ lệ tách Validation từ tập Train gốc, trong khoảng (0, 1).
        seed: Seed cố định cho phép tách dữ liệu và thứ tự shuffle Train (>= 0).
        subset_size: Nếu truyền số nguyên >= 2, chỉ lấy ngẫu nhiên subset_size mẫu
            để chạy smoke test nhanh (tập Test lấy tối đa subset_size mẫu).
        num_workers: Số luồng tải dữ liệu (mặc định 0 để ổn định trên Windows).

    Returns:
        tuple: (train_loader, val_loader, test_loader, class_names)
    """
    root = _validate_data_dir(data_dir)
    bs = _validate_int(batch_size, "batch_size", min_value=1)
    ratio = _validate_val_ratio(val_ratio)
    validated_seed = _validate_int(seed, "seed", min_value=0)
    workers = _validate_int(num_workers, "num_workers", min_value=0)
    if subset_size is not None:
        _validate_int(subset_size, "subset_size", min_value=2)

    train_transform = build_transforms(IMAGE_SIZE)
    eval_transform = build_transforms(IMAGE_SIZE)

    # Tách riêng 2 instance dataset cho Train và Val để tránh ảnh hưởng chéo
    # nếu sau này bổ sung Data Augmentation riêng cho Train.
    try:
        full_train_for_train = datasets.CIFAR10(
            root=str(root),
            train=True,
            download=True,
            transform=train_transform,
        )
        full_train_for_val = datasets.CIFAR10(
            root=str(root),
            train=True,
            download=False,
            transform=eval_transform,
        )
        full_test = datasets.CIFAR10(
            root=str(root),
            train=False,
            download=False,
            transform=eval_transform,
        )
    except (ValueError, TypeError, NotADirectoryError):
        raise
    except Exception as exc:
        raise RuntimeError(f"Không thể tải hoặc đọc dữ liệu CIFAR-10 tại '{root}': {exc}") from exc

    train_total = len(full_train_for_train)
    if train_total < 2:
        raise ValueError(f"Tập Train CIFAR-10 không đủ mẫu để tách Train/Val: {train_total}")
    if len(full_train_for_val) != train_total:
        raise ValueError("Số lượng mẫu giữa dataset Train và Val không khớp nhau.")
    if len(full_test) == 0:
        raise ValueError("Tập Test CIFAR-10 đang rỗng.")

    class_names = list(getattr(full_train_for_train, "classes", []))
    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"CIFAR-10 phải có đúng {NUM_CLASSES} lớp, nhận được: {len(class_names)}"
        )

    train_indices, val_indices = split_indices(
        total_size=train_total,
        val_ratio=ratio,
        seed=validated_seed,
        subset_size=subset_size,
    )

    train_dataset = Subset(full_train_for_train, train_indices)
    val_dataset = Subset(full_train_for_val, val_indices)

    if subset_size is not None:
        test_count = min(subset_size, len(full_test))
        test_gen = torch.Generator().manual_seed(validated_seed + 1)
        test_indices = torch.randperm(len(full_test), generator=test_gen)[:test_count].tolist()
        test_dataset: Subset | datasets.CIFAR10 = Subset(full_test, test_indices)
    else:
        test_dataset = full_test

    pin_memory = torch.cuda.is_available()
    shuffle_gen = torch.Generator().manual_seed(validated_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
        generator=shuffle_gen,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, class_names
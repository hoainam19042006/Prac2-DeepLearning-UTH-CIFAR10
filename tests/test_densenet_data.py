"""Unit tests (5 nhóm chuẩn + leakage check) cho Module 1: src/densenet_data.py."""

from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from src import densenet_data
from src.densenet_data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_transforms,
    get_cifar10_loaders,
    split_indices,
)
from src.densenet_env import setup_environment

FAKE_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


class FakeCIFAR10:
    """Dataset giả lập có cùng giao diện với torchvision.datasets.CIFAR10."""

    classes = FAKE_CLASSES

    def __init__(
        self,
        root: str,
        train: bool = True,
        download: bool = False,
        transform=None,
    ) -> None:
        self.root = root
        self.train = train
        self.download = download
        self.transform = transform
        self.size = 100 if train else 40
        self.targets = [i % 10 for i in range(self.size)]

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int):
        color = ((idx * 5) % 256, (idx * 7) % 256, (idx * 9) % 256)
        image = Image.new("RGB", (32, 32), color=color)
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[idx]


@pytest.fixture
def mock_cifar10(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(densenet_data.datasets, "CIFAR10", FakeCIFAR10)


# 1. NORMAL CASES
def test_get_cifar10_loaders_normal(tmp_path: Path, mock_cifar10: None) -> None:
    train_loader, val_loader, test_loader, class_names = get_cifar10_loaders(
        data_dir=tmp_path,
        batch_size=16,
        val_ratio=0.1,
        seed=42,
        num_workers=0,
    )

    assert isinstance(train_loader, DataLoader)
    assert isinstance(val_loader, DataLoader)
    assert isinstance(test_loader, DataLoader)
    assert class_names == FAKE_CLASSES
    assert len(train_loader.dataset) == 90
    assert len(val_loader.dataset) == 10
    assert len(test_loader.dataset) == 40

    images, labels = next(iter(train_loader))
    assert images.shape == (16, 3, 224, 224)
    assert labels.shape == (16,)
    assert images.dtype == torch.float32
    assert images.min().item() >= -2.5
    assert images.max().item() <= 3.0


def test_build_transforms_exact_imagenet_normalization() -> None:
    transform = build_transforms(image_size=224)
    solid_red = Image.new("RGB", (32, 32), color=(255, 0, 0))
    tensor = transform(solid_red)

    expected = torch.tensor(
        [
            (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0],
            (0.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1],
            (0.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2],
        ],
        dtype=torch.float32,
    )
    assert tensor.shape == (3, 224, 224)
    assert torch.allclose(tensor[:, 0, 0], expected, atol=1e-4)


# 2. INVALID INPUT CASES
@pytest.mark.parametrize("bad_bs", [0, -1, -32])
def test_invalid_batch_size_value(tmp_path: Path, mock_cifar10: None, bad_bs: int) -> None:
    with pytest.raises(ValueError, match="batch_size phải >= 1"):
        get_cifar10_loaders(data_dir=tmp_path, batch_size=bad_bs)


@pytest.mark.parametrize("bad_bs", [16.5, "32", True, None])
def test_invalid_batch_size_type(tmp_path: Path, mock_cifar10: None, bad_bs) -> None:
    with pytest.raises(TypeError, match="batch_size phải là số nguyên"):
        get_cifar10_loaders(data_dir=tmp_path, batch_size=bad_bs)


@pytest.mark.parametrize("bad_ratio", [0.0, 1.0, -0.1, 1.5, float("nan"), float("inf")])
def test_invalid_val_ratio_value(tmp_path: Path, mock_cifar10: None, bad_ratio: float) -> None:
    with pytest.raises(ValueError, match="val_ratio phải nằm trong khoảng"):
        get_cifar10_loaders(data_dir=tmp_path, val_ratio=bad_ratio)


@pytest.mark.parametrize("bad_ratio", ["0.1", True, None])
def test_invalid_val_ratio_type(tmp_path: Path, mock_cifar10: None, bad_ratio) -> None:
    with pytest.raises(TypeError, match="val_ratio phải là số thực"):
        get_cifar10_loaders(data_dir=tmp_path, val_ratio=bad_ratio)


@pytest.mark.parametrize("bad_seed", [-1, -42])
def test_invalid_seed_value(tmp_path: Path, mock_cifar10: None, bad_seed: int) -> None:
    with pytest.raises(ValueError, match="seed phải >= 0"):
        get_cifar10_loaders(data_dir=tmp_path, seed=bad_seed)


@pytest.mark.parametrize("bad_workers", [-1, -4])
def test_invalid_num_workers(tmp_path: Path, mock_cifar10: None, bad_workers: int) -> None:
    with pytest.raises(ValueError, match="num_workers phải >= 0"):
        get_cifar10_loaders(data_dir=tmp_path, num_workers=bad_workers)


@pytest.mark.parametrize("bad_subset", [0, 1, -10, 101])
def test_invalid_subset_size(tmp_path: Path, mock_cifar10: None, bad_subset: int) -> None:
    with pytest.raises(ValueError, match="subset_size"):
        get_cifar10_loaders(data_dir=tmp_path, subset_size=bad_subset)


@pytest.mark.parametrize("bad_dir", ["", "   ", None])
def test_invalid_data_dir_empty(mock_cifar10: None, bad_dir) -> None:
    with pytest.raises(ValueError, match="data_dir không được rỗng"):
        get_cifar10_loaders(data_dir=bad_dir)


def test_invalid_data_dir_type(mock_cifar10: None) -> None:
    with pytest.raises(TypeError, match="data_dir phải là str hoặc Path"):
        get_cifar10_loaders(data_dir=123)  # type: ignore[arg-type]


# 3. EDGE CASES
def test_edge_seed_zero_and_min_subset(tmp_path: Path, mock_cifar10: None) -> None:
    train_loader, val_loader, test_loader, _ = get_cifar10_loaders(
        data_dir=tmp_path,
        batch_size=4,
        val_ratio=0.1,
        seed=0,
        subset_size=2,
    )
    assert len(train_loader.dataset) == 1
    assert len(val_loader.dataset) == 1
    assert len(test_loader.dataset) == 2


def test_edge_batch_size_larger_than_dataset(tmp_path: Path, mock_cifar10: None) -> None:
    train_loader, val_loader, test_loader, _ = get_cifar10_loaders(
        data_dir=tmp_path,
        batch_size=500,
        val_ratio=0.2,
        seed=42,
    )
    assert len(train_loader) == 1
    assert len(val_loader) == 1
    assert len(test_loader) == 1


def test_edge_tiny_val_ratio_still_non_empty(tmp_path: Path, mock_cifar10: None) -> None:
    train_idx, val_idx = split_indices(total_size=100, val_ratio=0.001, seed=42)
    assert len(val_idx) == 1
    assert len(train_idx) == 99


# 4. FAILURE CASES
def test_failure_data_dir_is_file(tmp_path: Path, mock_cifar10: None) -> None:
    fake_file = tmp_path / "not_a_dir.txt"
    fake_file.write_text("hello", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        get_cifar10_loaders(data_dir=fake_file)


def test_failure_download_runtime_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args, **kwargs):
        raise OSError("Network unreachable")

    monkeypatch.setattr(densenet_data.datasets, "CIFAR10", _boom)
    with pytest.raises(RuntimeError, match="Không thể tải hoặc đọc dữ liệu CIFAR-10"):
        get_cifar10_loaders(data_dir=tmp_path)


def test_failure_empty_train_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class EmptyCIFAR10(FakeCIFAR10):
        def __init__(self, root: str, train: bool = True, download: bool = False, transform=None) -> None:
            super().__init__(root, train, download, transform)
            self.size = 0
            self.targets = []

    monkeypatch.setattr(densenet_data.datasets, "CIFAR10", EmptyCIFAR10)
    with pytest.raises(ValueError, match="không đủ mẫu"):
        get_cifar10_loaders(data_dir=tmp_path)


def test_failure_wrong_class_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class WrongClassesCIFAR10(FakeCIFAR10):
        classes = ["cat", "dog"]

    monkeypatch.setattr(densenet_data.datasets, "CIFAR10", WrongClassesCIFAR10)
    with pytest.raises(ValueError, match="đúng 10 lớp"):
        get_cifar10_loaders(data_dir=tmp_path)


# 5. INTEGRATION & AI/ML CHECKS (0% LEAKAGE + REPRODUCIBILITY)
def test_zero_data_leakage_and_separate_instances(tmp_path: Path, mock_cifar10: None) -> None:
    train_loader, val_loader, _, _ = get_cifar10_loaders(
        data_dir=tmp_path,
        batch_size=16,
        val_ratio=0.2,
        seed=42,
    )
    train_subset = train_loader.dataset
    val_subset = val_loader.dataset
    assert isinstance(train_subset, Subset)
    assert isinstance(val_subset, Subset)

    train_set = set(train_subset.indices)
    val_set = set(val_subset.indices)
    assert train_set.isdisjoint(val_set)
    assert len(train_set) + len(val_set) == 100
    assert train_subset.dataset is not val_subset.dataset


def test_reproducible_split_and_batch_order(tmp_path: Path, mock_cifar10: None) -> None:
    tr1, va1, _, _ = get_cifar10_loaders(data_dir=tmp_path, batch_size=16, val_ratio=0.1, seed=42)
    tr2, va2, _, _ = get_cifar10_loaders(data_dir=tmp_path, batch_size=16, val_ratio=0.1, seed=42)
    tr_other, _, _, _ = get_cifar10_loaders(data_dir=tmp_path, batch_size=16, val_ratio=0.1, seed=99)

    assert tr1.dataset.indices == tr2.dataset.indices  # type: ignore[attr-defined]
    assert va1.dataset.indices == va2.dataset.indices  # type: ignore[attr-defined]
    assert tr1.dataset.indices != tr_other.dataset.indices  # type: ignore[attr-defined]

    x1, y1 = next(iter(tr1))
    x2, y2 = next(iter(tr2))
    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)


def test_integration_with_env_module(tmp_path: Path, mock_cifar10: None) -> None:
    env = setup_environment(seed=42, base_dir=tmp_path)
    train_loader, val_loader, test_loader, class_names = get_cifar10_loaders(
        data_dir=env["paths"]["data"],
        batch_size=8,
        val_ratio=0.1,
        seed=env["seed"],
        subset_size=20,
    )
    assert len(train_loader.dataset) == 18
    assert len(val_loader.dataset) == 2
    assert len(test_loader.dataset) == 20
    assert len(class_names) == 10
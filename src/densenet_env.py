"""Module 0: Cấu hình môi trường chạy (VS Code Windows / CUDA / CPU) và cố định seed."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

REQUIRED_DIRS = ("data", "checkpoints", "runs", "report")


def set_seed(seed: int = 42) -> None:
    """Cố định random seed cho Python, NumPy, PyTorch và CUDA để tái lập kết quả."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed phải là số nguyên (int), nhận được: {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed phải >= 0, nhận được: {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Tự động nhận diện thiết bị tính toán (ưu tiên CUDA GPU, lùi về CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_environment(seed: int = 42, base_dir: str | Path = ".") -> dict[str, Any]:
    """Khởi tạo môi trường huấn luyện: cố định seed, chọn device và tạo thư mục chuẩn.

    Args:
        seed: Giá trị seed không âm (mặc định 42 theo README).
        base_dir: Thư mục gốc của dự án.

    Returns:
        dict gồm:
            - "device": torch.device ("cuda" hoặc "cpu")
            - "seed": int
            - "paths": dict[str, Path] cho data, checkpoints, runs, report
    """
    set_seed(seed)

    if base_dir is None or (isinstance(base_dir, str) and not base_dir.strip()):
        raise ValueError("base_dir không được rỗng hoặc None.")

    root = Path(base_dir).resolve()
    if root.exists() and root.is_file():
        raise NotADirectoryError(f"base_dir đang trỏ tới một file, không phải thư mục: {root}")

    paths: dict[str, Path] = {}
    for name in REQUIRED_DIRS:
        dir_path = root / name
        dir_path.mkdir(parents=True, exist_ok=True)
        paths[name] = dir_path

    return {
        "device": get_device(),
        "seed": seed,
        "paths": paths,
    }
"""Module 2: Phân tích và xây dựng pre-trained DenseNet121 (TL & FT) cho CIFAR-10."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torchvision import models
from torchvision.models import DenseNet121_Weights

VALID_MODES: tuple[str, ...] = ("tl", "ft")
FT_UNFROZEN_FEATURE_BLOCKS: tuple[str, ...] = ("denseblock4", "norm5")


def _validate_mode(mode: object) -> str:
    if not isinstance(mode, str):
        raise TypeError(f"mode phải là chuỗi (str), nhận được: {type(mode).__name__}")
    normalized = mode.strip().lower()
    if normalized not in VALID_MODES:
        raise ValueError(
            f"mode chỉ nhận 'tl' hoặc 'ft', nhận được: {mode!r}"
        )
    return normalized


def _validate_num_classes(num_classes: object) -> int:
    if isinstance(num_classes, bool) or not isinstance(num_classes, int):
        raise TypeError(
            f"num_classes phải là số nguyên (int), nhận được: {type(num_classes).__name__}"
        )
    if num_classes < 2:
        raise ValueError(f"num_classes phải >= 2, nhận được: {num_classes}")
    return num_classes


def _validate_pretrained(pretrained: object) -> bool:
    if not isinstance(pretrained, bool):
        raise TypeError(
            f"pretrained phải là kiểu bool, nhận được: {type(pretrained).__name__}"
        )
    return pretrained


def _set_requires_grad(module: nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad = flag


def _record_block(
    blocks: dict[str, dict[str, Any]],
    block_name: str,
    params: list[nn.Parameter],
) -> None:
    if not params:
        return
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    frozen = total - trainable
    if trainable == 0:
        status = "frozen"
    elif trainable == total:
        status = "trainable"
    else:
        status = "partial"
    blocks[block_name] = {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "status": status,
    }


def build_densenet121(
    mode: str = "tl",
    num_classes: int = 10,
    pretrained: bool = True,
) -> nn.Module:
    """Xây dựng mô hình DenseNet121 cho bài toán phân loại CIFAR-10.

    Args:
        mode: Chiến lược huấn luyện:
            - "tl" (Transfer Learning): Đóng băng toàn bộ backbone `features`,
              chỉ mở băng lớp `classifier`.
            - "ft" (Fine-tuning): Đóng băng các khối đầu, chỉ mở băng
              `features.denseblock4`, `features.norm5` và `classifier`.
        num_classes: Số lớp đầu ra (>= 2, mặc định 10 cho CIFAR-10).
        pretrained: Nếu True, tải trọng số `DenseNet121_Weights.IMAGENET1K_V1`.

    Returns:
        nn.Module: Mô hình DenseNet121 đã thay lớp `classifier` và đặt `requires_grad`.
    """
    normalized_mode = _validate_mode(mode)
    classes = _validate_num_classes(num_classes)
    use_pretrained = _validate_pretrained(pretrained)

    weights = DenseNet121_Weights.IMAGENET1K_V1 if use_pretrained else None
    try:
        model = models.densenet121(weights=weights)
    except Exception as exc:
        raise RuntimeError(
            f"Không thể khởi tạo/tải DenseNet121 (pretrained={use_pretrained}): {exc}"
        ) from exc

    features = getattr(model, "features", None)
    classifier = getattr(model, "classifier", None)
    if not isinstance(features, nn.Module):
        raise RuntimeError("Kiến trúc DenseNet121 thiếu khối 'features' hợp lệ.")
    if not isinstance(classifier, nn.Linear):
        raise RuntimeError(
            "Kiến trúc DenseNet121 thiếu lớp 'classifier' dạng nn.Linear."
        )

    # Thay lớp phân loại cuối (1000 lớp ImageNet -> num_classes lớp CIFAR-10)
    in_features = classifier.in_features
    model.classifier = nn.Linear(in_features, classes)

    # Mặc định đóng băng toàn bộ mạng trước, sau đó mở băng đúng khối theo mode
    _set_requires_grad(model, False)

    if normalized_mode == "ft":
        for block_name in FT_UNFROZEN_FEATURE_BLOCKS:
            block = getattr(features, block_name, None)
            if not isinstance(block, nn.Module):
                raise RuntimeError(
                    f"Không tìm thấy khối 'features.{block_name}' để Fine-tuning."
                )
            _set_requires_grad(block, True)

    _set_requires_grad(model.classifier, True)
    return model


def summarize_model(model: nn.Module) -> dict[str, Any]:
    """Thống kê tổng số tham số, trainable/frozen, tỷ lệ (%) và các khối mở băng.

    Args:
        model: Đối tượng PyTorch `nn.Module`.

    Returns:
        dict gồm:
            - "total_params": int
            - "trainable_params": int
            - "frozen_params": int
            - "trainable_pct": float (0.0 -> 100.0)
            - "frozen_pct": float (0.0 -> 100.0)
            - "unfrozen_blocks": list[str]
            - "blocks": dict[str, dict[str, Any]] chi tiết từng khối chính
    """
    if not isinstance(model, nn.Module):
        raise TypeError(
            f"model phải là torch.nn.Module, nhận được: {type(model).__name__}"
        )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    if total_params == 0:
        trainable_pct = 0.0
        frozen_pct = 0.0
    else:
        trainable_pct = round(100.0 * trainable_params / total_params, 2)
        frozen_pct = round(100.0 * frozen_params / total_params, 2)

    blocks: dict[str, dict[str, Any]] = {}
    _record_block(blocks, "root", list(model.parameters(recurse=False)))

    for child_name, child_module in model.named_children():
        if child_name == "features" and any(child_module.named_children()):
            _record_block(
                blocks,
                f"{child_name}.__root__",
                list(child_module.parameters(recurse=False)),
            )
            for sub_name, sub_module in child_module.named_children():
                _record_block(blocks, f"{child_name}.{sub_name}", list(sub_module.parameters()))
        else:
            _record_block(blocks, child_name, list(child_module.parameters()))

    unfrozen_blocks = [
        name for name, info in blocks.items() if info["trainable"] > 0
    ]

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_pct": trainable_pct,
        "frozen_pct": frozen_pct,
        "unfrozen_blocks": unfrozen_blocks,
        "blocks": blocks,
    }
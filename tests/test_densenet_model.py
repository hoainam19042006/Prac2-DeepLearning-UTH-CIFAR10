"""Unit tests (5 nhóm chuẩn + requires_grad/gradient check) cho Module 2: src/densenet_model.py."""

from collections import OrderedDict
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torchvision.models import DenseNet121_Weights

from src import densenet_model
from src.densenet_env import setup_environment
from src.densenet_model import build_densenet121, summarize_model

FROZEN_BLOCKS_IN_FT = (
    "features.conv0.",
    "features.norm0.",
    "features.denseblock1.",
    "features.transition1.",
    "features.denseblock2.",
    "features.transition2.",
    "features.denseblock3.",
    "features.transition3.",
)
UNFROZEN_BLOCKS_IN_FT = (
    "features.denseblock4.",
    "features.norm5.",
    "classifier.",
)


class _FakeDenseNet(nn.Module):
    """Mô hình giả lập gọn nhẹ có cùng cấu trúc tên khối với DenseNet121."""

    def __init__(self, include_classifier: bool = True, include_ft_blocks: bool = True) -> None:
        super().__init__()
        layers: list[tuple[str, nn.Module]] = [
            ("denseblock1", nn.Conv2d(3, 4, kernel_size=1)),
        ]
        if include_ft_blocks:
            layers.append(("denseblock4", nn.Conv2d(4, 1024, kernel_size=1)))
            layers.append(("norm5", nn.BatchNorm2d(1024)))
        self.features = nn.Sequential(OrderedDict(layers))
        if include_classifier:
            self.classifier = nn.Linear(1024, 1000)


# 1. NORMAL CASES
def test_build_densenet121_tl_normal() -> None:
    model = build_densenet121(mode="tl", num_classes=10, pretrained=False)
    summary = summarize_model(model)

    assert isinstance(model, nn.Module)
    assert isinstance(model.classifier, nn.Linear)
    assert model.classifier.in_features == 1024
    assert model.classifier.out_features == 10

    for name, param in model.named_parameters():
        if name.startswith("classifier."):
            assert param.requires_grad is True, f"{name} phải được mở băng ở TL"
        else:
            assert param.requires_grad is False, f"{name} phải bị đóng băng ở TL"

    assert set(summary.keys()) == {
        "total_params",
        "trainable_params",
        "frozen_params",
        "trainable_pct",
        "frozen_pct",
        "unfrozen_blocks",
        "blocks",
    }
    assert summary["unfrozen_blocks"] == ["classifier"]
    assert summary["trainable_params"] == 1024 * 10 + 10
    assert summary["trainable_params"] + summary["frozen_params"] == summary["total_params"]
    assert sum(b["total"] for b in summary["blocks"].values()) == summary["total_params"]
    assert summary["blocks"]["features.denseblock1"]["status"] == "frozen"
    assert summary["blocks"]["features.denseblock4"]["status"] == "frozen"
    assert summary["blocks"]["classifier"]["status"] == "trainable"


def test_build_densenet121_ft_normal() -> None:
    tl_model = build_densenet121(mode="tl", num_classes=10, pretrained=False)
    ft_model = build_densenet121(mode="ft", num_classes=10, pretrained=False)

    tl_summary = summarize_model(tl_model)
    ft_summary = summarize_model(ft_model)

    for name, param in ft_model.named_parameters():
        if name.startswith(UNFROZEN_BLOCKS_IN_FT):
            assert param.requires_grad is True, f"{name} phải được mở băng ở FT"
        elif name.startswith(FROZEN_BLOCKS_IN_FT):
            assert param.requires_grad is False, f"{name} phải bị đóng băng ở FT"
        else:
            pytest.fail(f"Tham số không nằm trong danh sách kiểm tra: {name}")

    assert ft_summary["unfrozen_blocks"] == [
        "features.denseblock4",
        "features.norm5",
        "classifier",
    ]
    assert ft_summary["total_params"] == tl_summary["total_params"]
    assert ft_summary["trainable_params"] > tl_summary["trainable_params"]
    assert ft_summary["blocks"]["features.denseblock1"]["status"] == "frozen"
    assert ft_summary["blocks"]["features.denseblock2"]["status"] == "frozen"
    assert ft_summary["blocks"]["features.denseblock3"]["status"] == "frozen"
    assert ft_summary["blocks"]["features.denseblock4"]["status"] == "trainable"
    assert ft_summary["blocks"]["features.norm5"]["status"] == "trainable"
    assert ft_summary["blocks"]["classifier"]["status"] == "trainable"


def test_pretrained_flag_passes_expected_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_weights: list[object] = []

    def _fake_densenet121(weights=None):
        captured_weights.append(weights)
        return _FakeDenseNet()

    monkeypatch.setattr(densenet_model.models, "densenet121", _fake_densenet121)

    build_densenet121(mode="tl", num_classes=10, pretrained=True)
    build_densenet121(mode="ft", num_classes=10, pretrained=False)

    assert captured_weights == [DenseNet121_Weights.IMAGENET1K_V1, None]


def test_mode_strips_and_ignores_case(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        densenet_model.models,
        "densenet121",
        lambda weights=None: _FakeDenseNet(),
    )
    tl_model = build_densenet121(mode="  TL ", num_classes=10, pretrained=False)
    ft_model = build_densenet121(mode="FT", num_classes=10, pretrained=False)

    assert summarize_model(tl_model)["unfrozen_blocks"] == ["classifier"]
    assert summarize_model(ft_model)["unfrozen_blocks"] == [
        "features.denseblock4",
        "features.norm5",
        "classifier",
    ]


# 2. INVALID INPUT CASES
@pytest.mark.parametrize("bad_mode", ["", "   ", "full", "freeze", "unfreeze", "resnet"])
def test_invalid_mode_value(bad_mode: str) -> None:
    with pytest.raises(ValueError, match="mode chỉ nhận 'tl' hoặc 'ft'"):
        build_densenet121(mode=bad_mode, pretrained=False)


@pytest.mark.parametrize("bad_mode", [None, 123, True, ["tl"]])
def test_invalid_mode_type(bad_mode) -> None:
    with pytest.raises(TypeError, match="mode phải là chuỗi"):
        build_densenet121(mode=bad_mode, pretrained=False)


@pytest.mark.parametrize("bad_classes", [1, 0, -5])
def test_invalid_num_classes_value(bad_classes: int) -> None:
    with pytest.raises(ValueError, match="num_classes phải >= 2"):
        build_densenet121(num_classes=bad_classes, pretrained=False)


@pytest.mark.parametrize("bad_classes", [10.5, "10", True, None])
def test_invalid_num_classes_type(bad_classes) -> None:
    with pytest.raises(TypeError, match="num_classes phải là số nguyên"):
        build_densenet121(num_classes=bad_classes, pretrained=False)


@pytest.mark.parametrize("bad_pretrained", ["true", 1, 0, None])
def test_invalid_pretrained_type(bad_pretrained) -> None:
    with pytest.raises(TypeError, match="pretrained phải là kiểu bool"):
        build_densenet121(pretrained=bad_pretrained)


@pytest.mark.parametrize("bad_model", [None, "densenet121", 42])
def test_summarize_model_invalid_type(bad_model) -> None:
    with pytest.raises(TypeError, match="model phải là torch.nn.Module"):
        summarize_model(bad_model)


# 3. EDGE CASES
def test_edge_binary_num_classes() -> None:
    model = build_densenet121(mode="tl", num_classes=2, pretrained=False)
    summary = summarize_model(model)
    assert model.classifier.out_features == 2
    assert summary["trainable_params"] == 1024 * 2 + 2


def test_edge_summarize_empty_model() -> None:
    summary = summarize_model(nn.Sequential())
    assert summary["total_params"] == 0
    assert summary["trainable_params"] == 0
    assert summary["frozen_params"] == 0
    assert summary["trainable_pct"] == 0.0
    assert summary["frozen_pct"] == 0.0
    assert summary["unfrozen_blocks"] == []
    assert summary["blocks"] == {}


def test_edge_summarize_flat_linear_module() -> None:
    summary = summarize_model(nn.Linear(4, 2))
    assert summary["total_params"] == 10
    assert summary["trainable_params"] == 10
    assert summary["frozen_params"] == 0
    assert summary["unfrozen_blocks"] == ["root"]
    assert summary["blocks"]["root"]["status"] == "trainable"


def test_edge_summarize_partial_block() -> None:
    layer = nn.Linear(4, 2)
    layer.bias.requires_grad = False
    summary = summarize_model(layer)
    assert summary["trainable_params"] == 8
    assert summary["frozen_params"] == 2
    assert summary["blocks"]["root"]["status"] == "partial"
    assert summary["unfrozen_blocks"] == ["root"]


# 4. FAILURE CASES
def test_failure_weight_download_wrapped_as_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(weights=None):
        raise OSError("Weight download failed")

    monkeypatch.setattr(densenet_model.models, "densenet121", _boom)
    with pytest.raises(RuntimeError, match="Không thể khởi tạo/tải DenseNet121"):
        build_densenet121(mode="tl", pretrained=True)


def test_failure_missing_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        densenet_model.models,
        "densenet121",
        lambda weights=None: _FakeDenseNet(include_classifier=False),
    )
    with pytest.raises(RuntimeError, match="thiếu lớp 'classifier'"):
        build_densenet121(mode="tl", pretrained=False)


def test_failure_missing_ft_block(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        densenet_model.models,
        "densenet121",
        lambda weights=None: _FakeDenseNet(include_ft_blocks=False),
    )
    with pytest.raises(RuntimeError, match="features.denseblock4"):
        build_densenet121(mode="ft", pretrained=False)


# 5. INTEGRATION TESTS (Forward/Backward gradient flow + env device)
def test_integration_backward_gradients_tl_and_ft() -> None:
    criterion = nn.CrossEntropyLoss()
    x = torch.randn(4, 3, 224, 224)
    y = torch.tensor([0, 3, 7, 9])

    # TL: gradient chỉ xuất hiện ở classifier
    tl_model = build_densenet121(mode="tl", num_classes=10, pretrained=False)
    tl_model.train()
    tl_loss = criterion(tl_model(x), y)
    tl_loss.backward()
    for name, param in tl_model.named_parameters():
        if name.startswith("classifier."):
            assert param.grad is not None, f"Thiếu gradient tại {name} (TL)"
        else:
            assert param.grad is None, f"Rò rỉ gradient tại {name} (TL)"

    # FT: gradient chỉ xuất hiện ở denseblock4, norm5, classifier
    ft_model = build_densenet121(mode="ft", num_classes=10, pretrained=False)
    ft_model.train()
    ft_loss = criterion(ft_model(x), y)
    ft_loss.backward()
    for name, param in ft_model.named_parameters():
        if name.startswith(UNFROZEN_BLOCKS_IN_FT):
            assert param.grad is not None, f"Thiếu gradient tại {name} (FT)"
        else:
            assert param.grad is None, f"Rò rỉ gradient tại {name} (FT)"


def test_integration_with_env_device(tmp_path: Path) -> None:
    env = setup_environment(seed=42, base_dir=tmp_path)
    model = build_densenet121(mode="tl", num_classes=10, pretrained=False).to(env["device"])
    model.eval()
    x = torch.randn(2, 3, 224, 224, device=env["device"])
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()
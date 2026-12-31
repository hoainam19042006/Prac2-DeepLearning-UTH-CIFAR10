"""Unit tests (5 nhóm chuẩn + TensorBoard/Checkpoint/Frozen BN) cho Module 3: src/densenet_trainer.py."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader, TensorDataset

from src import densenet_trainer
from src.densenet_env import setup_environment
from src.densenet_model import build_densenet121
from src.densenet_trainer import evaluate_epoch, fit_model, train_one_epoch


def _make_toy_loaders(
    n_train: int = 16,
    n_val: int = 8,
    batch_size: int = 4,
    in_features: int = 8,
    num_classes: int = 3,
) -> tuple[DataLoader, DataLoader]:
    gen = torch.Generator().manual_seed(42)
    x_tr = torch.randn(n_train, in_features, generator=gen)
    y_tr = torch.randint(0, num_classes, (n_train,), generator=gen)
    x_va = torch.randn(n_val, in_features, generator=gen)
    y_va = torch.randint(0, num_classes, (n_val,), generator=gen)
    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


class _MixedBNModel(nn.Module):
    """Mô hình nhỏ gồm 1 lớp BatchNorm2d đóng băng và 1 lớp BatchNorm2d đang huấn luyện."""

    def __init__(self) -> None:
        super().__init__()
        self.frozen_bn = nn.BatchNorm2d(3)
        for p in self.frozen_bn.parameters():
            p.requires_grad = False
        self.active_bn = nn.BatchNorm2d(3)
        self.head = nn.Linear(3, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frozen_bn(x)
        x = self.active_bn(x)
        return self.head(x.mean(dim=(2, 3)))


# 1. NORMAL CASES
def test_train_and_evaluate_one_epoch_normal() -> None:
    torch.manual_seed(42)
    model = nn.Linear(8, 3)
    before_weight = model.weight.detach().clone()
    train_loader, val_loader = _make_toy_loaders()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    tr_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device="cpu")
    va_metrics = evaluate_epoch(model, val_loader, criterion, device="cpu")

    assert set(tr_metrics.keys()) == {"loss", "acc"}
    assert set(va_metrics.keys()) == {"loss", "acc"}
    assert tr_metrics["loss"] >= 0.0 and torch.isfinite(torch.tensor(tr_metrics["loss"]))
    assert va_metrics["loss"] >= 0.0 and torch.isfinite(torch.tensor(va_metrics["loss"]))
    assert 0.0 <= tr_metrics["acc"] <= 1.0
    assert 0.0 <= va_metrics["acc"] <= 1.0
    assert not torch.equal(before_weight, model.weight.detach())


@pytest.mark.parametrize("opt_name", ["adam", "  SGD "])
def test_fit_model_saves_and_reloads_best_checkpoint(tmp_path: Path, opt_name: str) -> None:
    torch.manual_seed(42)
    model = nn.Linear(8, 3)
    train_loader, val_loader = _make_toy_loaders()
    ckpt_path = tmp_path / "checkpoints" / "best.pth"
    run_dir = tmp_path / "runs" / "exp"

    result = fit_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config={
            "epochs": 2,
            "lr": 1e-2,
            "optimizer": opt_name,
            "mode": "tl",
            "device": "cpu",
            "run_dir": run_dir,
            "ckpt_path": ckpt_path,
        },
    )

    assert set(result.keys()) == {"history", "best_val_acc", "best_epoch", "best_ckpt_path"}
    for key in ("train_loss", "train_acc", "val_loss", "val_acc"):
        assert len(result["history"][key]) == 2
    assert 1 <= result["best_epoch"] <= 2
    assert result["best_ckpt_path"] == ckpt_path.resolve()
    assert ckpt_path.is_file()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert set(ckpt.keys()) >= {
        "epoch",
        "val_acc",
        "val_loss",
        "mode",
        "optimizer",
        "lr",
        "model_state_dict",
    }
    assert ckpt["epoch"] == result["best_epoch"]
    assert ckpt["val_acc"] == pytest.approx(result["best_val_acc"])
    assert ckpt["mode"] == "tl"
    assert ckpt["optimizer"] == opt_name.strip().lower()
    assert ckpt["lr"] == pytest.approx(1e-2)

    reloaded = nn.Linear(8, 3)
    reloaded.load_state_dict(ckpt["model_state_dict"])
    reloaded.eval()
    x_sample, _ = next(iter(val_loader))
    with torch.no_grad():
        logits = reloaded(x_sample)
    assert logits.shape == (4, 3)


def test_fit_model_writes_tensorboard_scalars(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = nn.Linear(8, 3)
    train_loader, val_loader = _make_toy_loaders()
    run_dir = tmp_path / "runs" / "tb_test"

    fit_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config={
            "epochs": 2,
            "lr": 1e-2,
            "optimizer": "adam",
            "mode": "ft",
            "device": "cpu",
            "run_dir": run_dir,
            "ckpt_path": tmp_path / "ckpt.pth",
        },
    )

    event_files = list(run_dir.glob("events.out.tfevents.*"))
    assert len(event_files) >= 1

    accumulator = EventAccumulator(str(run_dir))
    accumulator.Reload()
    scalar_tags = set(accumulator.Tags().get("scalars", []))
    expected_tags = {"Loss/Train", "Loss/Validation", "Accuracy/Train", "Accuracy/Validation"}
    assert expected_tags.issubset(scalar_tags)
    for tag in expected_tags:
        events = accumulator.Scalars(tag)
        assert [e.step for e in events] == [1, 2]
        if tag.startswith("Accuracy/"):
            assert all(0.0 <= e.value <= 100.0 for e in events)

def test_frozen_bn_stays_eval_during_train() -> None:
    x = torch.full((4, 3, 4, 4), 10.0)
    y = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    criterion = nn.CrossEntropyLoss()

    # Khi frozen_bn_eval=True -> frozen_bn giữ eval(), running_mean không đổi
    model_keep = _MixedBNModel()
    frozen_mean_before = model_keep.frozen_bn.running_mean.clone()
    active_mean_before = model_keep.active_bn.running_mean.clone()
    opt_keep = torch.optim.SGD([p for p in model_keep.parameters() if p.requires_grad], lr=0.01)

    train_one_epoch(model_keep, loader, criterion, opt_keep, device="cpu", frozen_bn_eval=True)
    assert model_keep.frozen_bn.training is False
    assert model_keep.active_bn.training is True
    assert torch.equal(model_keep.frozen_bn.running_mean, frozen_mean_before)
    assert not torch.equal(model_keep.active_bn.running_mean, active_mean_before)

    # Khi frozen_bn_eval=False -> frozen_bn chuyển train(), running_mean thay đổi
    model_update = _MixedBNModel()
    frozen_mean_before_2 = model_update.frozen_bn.running_mean.clone()
    opt_update = torch.optim.SGD(
        [p for p in model_update.parameters() if p.requires_grad], lr=0.01
    )

    train_one_epoch(
        model_update, loader, criterion, opt_update, device="cpu", frozen_bn_eval=False
    )
    assert model_update.frozen_bn.training is True
    assert not torch.equal(model_update.frozen_bn.running_mean, frozen_mean_before_2)


# 2. INVALID INPUT CASES
@pytest.mark.parametrize("bad_lr", [0.0, -1e-3, float("nan"), float("inf")])
def test_invalid_lr_value(tmp_path: Path, bad_lr: float) -> None:
    tr, va = _make_toy_loaders()
    with pytest.raises(ValueError, match="lr phải"):
        fit_model(
            nn.Linear(8, 3),
            tr,
            va,
            {"lr": bad_lr, "device": "cpu", "run_dir": tmp_path / "r", "ckpt_path": tmp_path / "c.pth"},
        )


@pytest.mark.parametrize("bad_epochs", [0, -2])
def test_invalid_epochs_value(tmp_path: Path, bad_epochs: int) -> None:
    tr, va = _make_toy_loaders()
    with pytest.raises(ValueError, match="epochs phải >= 1"):
        fit_model(
            nn.Linear(8, 3),
            tr,
            va,
            {"epochs": bad_epochs, "device": "cpu", "run_dir": tmp_path / "r", "ckpt_path": tmp_path / "c.pth"},
        )


@pytest.mark.parametrize("bad_opt", ["rmsprop", "", "   "])
def test_invalid_optimizer_name(tmp_path: Path, bad_opt: str) -> None:
    tr, va = _make_toy_loaders()
    with pytest.raises(ValueError, match="optimizer"):
        fit_model(
            nn.Linear(8, 3),
            tr,
            va,
            {"optimizer": bad_opt, "device": "cpu", "run_dir": tmp_path / "r", "ckpt_path": tmp_path / "c.pth"},
        )


def test_invalid_config_and_object_types(tmp_path: Path) -> None:
    tr, va = _make_toy_loaders()
    model = nn.Linear(8, 3)

    with pytest.raises(TypeError, match="config phải là dict"):
        fit_model(model, tr, va, ["not-a-dict"])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="model phải là torch.nn.Module"):
        evaluate_epoch("not-a-model", va, nn.CrossEntropyLoss(), "cpu")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="criterion phải là hàm mất mát"):
        evaluate_epoch(model, va, "ce", "cpu")

    with pytest.raises(TypeError, match="optimizer phải là torch.optim.Optimizer"):
        train_one_epoch(model, tr, nn.CrossEntropyLoss(), "adam", "cpu")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="frozen_bn_eval phải là kiểu bool"):
        train_one_epoch(model, tr, nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters()), "cpu", frozen_bn_eval=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="device không hợp lệ"):
        evaluate_epoch(model, va, nn.CrossEntropyLoss(), "nonexistent_device")


def test_invalid_paths(tmp_path: Path) -> None:
    tr, va = _make_toy_loaders()
    existing_file = tmp_path / "file.txt"
    existing_file.write_text("x", encoding="utf-8")
    existing_dir = tmp_path / "dir"
    existing_dir.mkdir()

    with pytest.raises(NotADirectoryError):
        fit_model(
            nn.Linear(8, 3),
            tr,
            va,
            {"device": "cpu", "run_dir": existing_file, "ckpt_path": tmp_path / "c.pth"},
        )

    with pytest.raises(IsADirectoryError):
        fit_model(
            nn.Linear(8, 3),
            tr,
            va,
            {"device": "cpu", "run_dir": tmp_path / "r", "ckpt_path": existing_dir},
        )


# 3. EDGE CASES
def test_edge_single_epoch_single_sample(tmp_path: Path) -> None:
    tr, va = _make_toy_loaders(n_train=1, n_val=1, batch_size=1)
    result = fit_model(
        nn.Linear(8, 3),
        tr,
        va,
        {
            "epochs": 1,
            "lr": 1e-2,
            "device": "cpu",
            "run_dir": tmp_path / "r",
            "ckpt_path": tmp_path / "c.pth",
        },
    )
    assert result["best_epoch"] == 1
    assert result["best_val_acc"] in (0.0, 1.0)
    assert (tmp_path / "c.pth").is_file()


def test_edge_tie_break_saves_lower_val_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tr, va = _make_toy_loaders()
    monkeypatch.setattr(
        densenet_trainer,
        "train_one_epoch",
        lambda **kwargs: {"loss": 0.5, "acc": 0.5},
    )
    eval_seq = iter(
        [
            {"loss": 0.9, "acc": 0.75},
            {"loss": 0.4, "acc": 0.75},  # Hòa val_acc, nhưng val_loss thấp hơn -> cập nhật best
            {"loss": 0.6, "acc": 0.75},
        ]
    )
    monkeypatch.setattr(
        densenet_trainer,
        "evaluate_epoch",
        lambda **kwargs: next(eval_seq),
    )

    result = fit_model(
        nn.Linear(8, 3),
        tr,
        va,
        {
            "epochs": 3,
            "device": "cpu",
            "run_dir": tmp_path / "r",
            "ckpt_path": tmp_path / "c.pth",
        },
    )
    assert result["best_epoch"] == 2
    assert result["best_val_acc"] == pytest.approx(0.75)


def test_edge_non_affine_bn_does_not_crash() -> None:
    model = nn.Sequential(nn.BatchNorm2d(3, affine=False), nn.Flatten(), nn.Linear(3 * 4 * 4, 2))
    loader = DataLoader(TensorDataset(torch.randn(4, 3, 4, 4), torch.tensor([0, 1, 0, 1])), batch_size=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    metrics = train_one_epoch(model, loader, nn.CrossEntropyLoss(), opt, device="cpu", frozen_bn_eval=True)
    assert metrics["loss"] >= 0.0


# 4. FAILURE CASES
def test_failure_empty_loaders_and_no_trainable_params(tmp_path: Path) -> None:
    empty_loader = DataLoader(TensorDataset(torch.empty(0, 8), torch.empty(0, dtype=torch.long)))
    tr, va = _make_toy_loaders()

    with pytest.raises(ValueError, match="train_loader đang rỗng"):
        fit_model(
            nn.Linear(8, 3),
            empty_loader,
            va,
            {"device": "cpu", "run_dir": tmp_path / "r", "ckpt_path": tmp_path / "c.pth"},
        )

    with pytest.raises(ValueError, match="val_loader đang rỗng"):
        fit_model(
            nn.Linear(8, 3),
            tr,
            empty_loader,
            {"device": "cpu", "run_dir": tmp_path / "r", "ckpt_path": tmp_path / "c.pth"},
        )

    frozen_model = nn.Linear(8, 3)
    for p in frozen_model.parameters():
        p.requires_grad = False
    with pytest.raises(ValueError, match="requires_grad=True"):
        fit_model(
            frozen_model,
            tr,
            va,
            {"device": "cpu", "run_dir": tmp_path / "r", "ckpt_path": tmp_path / "c.pth"},
        )


def test_failure_bad_batch_structure() -> None:
    model = nn.Linear(8, 3)
    bad_loader = [(torch.randn(2, 8), torch.tensor([0, 1]), "extra")]
    with pytest.raises(ValueError, match="đúng 2 phần tử"):
        evaluate_epoch(model, bad_loader, nn.CrossEntropyLoss(), "cpu")  # type: ignore[arg-type]


def test_failure_nan_loss_closes_writer_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed_flag = {"closed": False}

    class _SpyWriter:
        def __init__(self, log_dir: str) -> None:
            self.log_dir = log_dir

        def add_scalar(self, *args, **kwargs) -> None:
            pass

        def flush(self) -> None:
            pass

        def close(self) -> None:
            closed_flag["closed"] = True

    monkeypatch.setattr(densenet_trainer, "SummaryWriter", _SpyWriter)

    def _nan_loss(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return outputs.sum() * float("nan")

    tr, va = _make_toy_loaders()
    with pytest.raises(RuntimeError, match="không hữu hạn"):
        fit_model(
            nn.Linear(8, 3),
            tr,
            va,
            {
                "epochs": 2,
                "criterion": _nan_loss,
                "device": "cpu",
                "run_dir": tmp_path / "r",
                "ckpt_path": tmp_path / "c.pth",
            },
        )
    assert closed_flag["closed"] is True


def test_failure_cuda_requested_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _, va = _make_toy_loaders()
    with pytest.raises(RuntimeError, match="không có CUDA khả dụng"):
        evaluate_epoch(nn.Linear(8, 3), va, nn.CrossEntropyLoss(), device="cuda")


# 5. INTEGRATION TEST (Module 0 + Module 2 + Module 3)
def test_integration_with_env_and_densenet121_tl(tmp_path: Path) -> None:
    env = setup_environment(seed=42, base_dir=tmp_path)
    model = build_densenet121(mode="tl", num_classes=10, pretrained=False)

    conv0_before = model.features.conv0.weight.detach().clone()
    norm0_mean_before = model.features.norm0.running_mean.detach().clone()
    clf_before = model.classifier.weight.detach().clone()

    x = torch.randn(4, 3, 224, 224)
    y = torch.tensor([0, 2, 5, 9])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)

    result = fit_model(
        model=model,
        train_loader=loader,
        val_loader=loader,
        config={
            "epochs": 1,
            "lr": 1e-3,
            "optimizer": "adam",
            "mode": "tl",
            "device": env["device"],
            "frozen_bn_eval": True,
            "run_dir": env["paths"]["runs"] / "int_tl",
            "ckpt_path": env["paths"]["checkpoints"] / "int_tl_best.pth",
        },
    )

    assert result["best_epoch"] == 1
    assert result["best_ckpt_path"].is_file()
    assert torch.equal(conv0_before, model.features.conv0.weight.detach().cpu())
    assert torch.equal(norm0_mean_before, model.features.norm0.running_mean.detach().cpu())
    assert not torch.equal(clf_before, model.classifier.weight.detach().cpu())
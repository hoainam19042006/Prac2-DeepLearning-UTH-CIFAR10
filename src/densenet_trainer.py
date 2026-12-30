"""Module 3: Vòng lặp huấn luyện/đánh giá, TensorBoard SummaryWriter và lưu Best Model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

VALID_OPTIMIZERS: tuple[str, ...] = ("adam", "sgd")


def _validate_int(value: object, name: str, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} phải là số nguyên (int), nhận được: {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} phải >= {min_value}, nhận được: {value}")
    return value


def _validate_float(
    value: object,
    name: str,
    min_value: float,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} phải là số thực (float), nhận được: {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} phải hữu hạn, nhận được: {value}")
    if strict_min:
        if num <= min_value:
            raise ValueError(f"{name} phải > {min_value}, nhận được: {value}")
    elif num < min_value:
        raise ValueError(f"{name} phải >= {min_value}, nhận được: {value}")
    if max_value is not None and num > max_value:
        raise ValueError(f"{name} phải <= {max_value}, nhận được: {value}")
    return num


def _validate_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} phải là kiểu bool, nhận được: {type(value).__name__}")
    return value


def _validate_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} phải là chuỗi (str), nhận được: {type(value).__name__}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} không được để rỗng.")
    return cleaned


def _validate_optimizer_name(value: object) -> str:
    name = _validate_non_empty_str(value, "optimizer").lower()
    if name not in VALID_OPTIMIZERS:
        raise ValueError(f"optimizer chỉ nhận 'adam' hoặc 'sgd', nhận được: {value!r}")
    return name


def _validate_device(device: object) -> torch.device:
    if not isinstance(device, (str, torch.device)):
        raise TypeError(
            f"device phải là torch.device hoặc str, nhận được: {type(device).__name__}"
        )
    try:
        dev = torch.device(device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"device không hợp lệ: {device!r}") from exc
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Đã yêu cầu thiết bị 'cuda' nhưng máy hiện tại không có CUDA khả dụng."
        )
    return dev


def _validate_model(model: object) -> nn.Module:
    if not isinstance(model, nn.Module):
        raise TypeError(f"model phải là torch.nn.Module, nhận được: {type(model).__name__}")
    return model


def _validate_criterion(criterion: object) -> Any:
    if not callable(criterion):
        raise TypeError(
            f"criterion phải là hàm mất mát callable (vd: nn.CrossEntropyLoss), nhận được: {type(criterion).__name__}"
        )
    return criterion


def _validate_loader(loader: object, name: str) -> Any:
    if loader is None:
        raise ValueError(f"{name} không được là None.")
    if not hasattr(loader, "__iter__"):
        raise TypeError(f"{name} phải là DataLoader hoặc iterable hợp lệ.")
    if hasattr(loader, "__len__") and len(loader) == 0:
        raise ValueError(f"{name} đang rỗng (0 batch).")
    if isinstance(loader, DataLoader) and hasattr(loader.dataset, "__len__"):
        if len(loader.dataset) == 0:
            raise ValueError(f"{name} chứa dataset rỗng (0 mẫu).")
    return loader


def _validate_dir_path(path_value: object, name: str) -> Path:
    if path_value is None or (isinstance(path_value, str) and not path_value.strip()):
        raise ValueError(f"{name} không được rỗng hoặc None.")
    if not isinstance(path_value, (str, Path)):
        raise TypeError(f"{name} phải là str hoặc Path, nhận được: {type(path_value).__name__}")
    resolved = Path(path_value).resolve()
    if resolved.exists() and resolved.is_file():
        raise NotADirectoryError(f"{name} đang trỏ tới một file, không phải thư mục: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _validate_file_path(path_value: object, name: str) -> Path:
    if path_value is None or (isinstance(path_value, str) and not path_value.strip()):
        raise ValueError(f"{name} không được rỗng hoặc None.")
    if not isinstance(path_value, (str, Path)):
        raise TypeError(f"{name} phải là str hoặc Path, nhận được: {type(path_value).__name__}")
    resolved = Path(path_value).resolve()
    if resolved.exists() and resolved.is_dir():
        raise IsADirectoryError(f"{name} đang trỏ tới một thư mục, không phải file: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _set_frozen_bn_eval(model: nn.Module) -> None:
    """Giữ các lớp BatchNorm bị đóng băng hoàn toàn ở chế độ eval() khi train."""
    for module in model.modules():
        if isinstance(module, _BatchNorm):
            params = list(module.parameters(recurse=False))
            if params and all(not p.requires_grad for p in params):
                module.eval()


def _get_trainable_params(model: nn.Module) -> list[nn.Parameter]:
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Mô hình không có tham số nào có requires_grad=True để huấn luyện.")
    return trainable


def _build_optimizer(
    trainable_params: list[nn.Parameter],
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    momentum: float,
) -> torch.optim.Optimizer:
    if optimizer_name == "adam":
        return torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
    return torch.optim.SGD(
        trainable_params,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )


def _unpack_batch(batch: object) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(batch, (tuple, list)) or len(batch) != 2:
        raise ValueError("Mỗi batch phải là tuple/list đúng 2 phần tử: (inputs, targets).")
    inputs, targets = batch
    if not isinstance(inputs, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError("inputs và targets trong batch phải là torch.Tensor.")
    if inputs.size(0) != targets.size(0):
        raise ValueError(
            f"Số mẫu inputs ({inputs.size(0)}) và targets ({targets.size(0)}) không khớp."
        )
    return inputs, targets


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: Any,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    frozen_bn_eval: bool = True,
) -> dict[str, float]:
    """Huấn luyện mô hình 1 epoch và trả về {'loss': float, 'acc': float [0..1]}."""
    net = _validate_model(model)
    data_loader = _validate_loader(loader, "train_loader")
    loss_fn = _validate_criterion(criterion)
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError(
            f"optimizer phải là torch.optim.Optimizer, nhận được: {type(optimizer).__name__}"
        )
    dev = _validate_device(device)
    keep_frozen_bn_eval = _validate_bool(frozen_bn_eval, "frozen_bn_eval")
    _get_trainable_params(net)

    net.to(dev)
    net.train()
    if keep_frozen_bn_eval:
        _set_frozen_bn_eval(net)

    non_blocking = dev.type == "cuda"
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in data_loader:
        inputs, targets = _unpack_batch(batch)
        batch_size = int(targets.size(0))
        if batch_size == 0:
            continue

        inputs = inputs.to(dev, non_blocking=non_blocking)
        targets = targets.to(dev, non_blocking=non_blocking)

        optimizer.zero_grad(set_to_none=True)
        outputs = net(inputs)
        loss = loss_fn(outputs, targets)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss không hữu hạn (NaN/Inf) khi huấn luyện: {loss.item()}")

        loss.backward()
        optimizer.step()

        running_loss += float(loss.item()) * batch_size
        preds = outputs.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += batch_size

    if total == 0:
        raise ValueError("train_loader không chứa mẫu dữ liệu nào.")

    return {
        "loss": running_loss / total,
        "acc": correct / total,
    }


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: Any,
    device: torch.device | str,
) -> dict[str, float]:
    """Đánh giá mô hình 1 epoch (không tính gradient) và trả về {'loss': float, 'acc': float [0..1]}."""
    net = _validate_model(model)
    data_loader = _validate_loader(loader, "val_loader")
    loss_fn = _validate_criterion(criterion)
    dev = _validate_device(device)

    net.to(dev)
    net.eval()

    non_blocking = dev.type == "cuda"
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in data_loader:
            inputs, targets = _unpack_batch(batch)
            batch_size = int(targets.size(0))
            if batch_size == 0:
                continue

            inputs = inputs.to(dev, non_blocking=non_blocking)
            targets = targets.to(dev, non_blocking=non_blocking)

            outputs = net(inputs)
            loss = loss_fn(outputs, targets)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss không hữu hạn (NaN/Inf) khi đánh giá: {loss.item()}")

            running_loss += float(loss.item()) * batch_size
            preds = outputs.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += batch_size

    if total == 0:
        raise ValueError("val_loader không chứa mẫu dữ liệu nào.")

    return {
        "loss": running_loss / total,
        "acc": correct / total,
    }


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Huấn luyện nhiều epoch, ghi log TensorBoard và lưu Best Model theo val_acc.

    Các khóa được hỗ trợ trong `config`:
        - epochs (int >= 1, mặc định 5)
        - lr (float > 0, mặc định 1e-3)
        - optimizer ("adam" | "sgd", mặc định "adam")
        - weight_decay (float >= 0, mặc định 0.0)
        - momentum (float trong [0, 1], mặc định 0.9 - dùng cho SGD)
        - mode (str, mặc định "tl" - lưu trong metadata checkpoint)
        - device (torch.device | str, mặc định CUDA nếu khả dụng else CPU)
        - frozen_bn_eval (bool, mặc định True)
        - run_dir (str | Path, mặc định runs/densenet121_<mode>)
        - ckpt_path (str | Path, mặc định checkpoints/densenet121_<mode>_best.pth)
        - criterion (callable, mặc định nn.CrossEntropyLoss())

    Returns:
        dict gồm:
            - "history": {"train_loss": [...], "train_acc": [...], "val_loss": [...], "val_acc": [...]}
            - "best_val_acc": float
            - "best_epoch": int
            - "best_ckpt_path": Path
    """
    net = _validate_model(model)
    _validate_loader(train_loader, "train_loader")
    _validate_loader(val_loader, "val_loader")
    if not isinstance(config, dict):
        raise TypeError(f"config phải là dict, nhận được: {type(config).__name__}")

    epochs = _validate_int(config.get("epochs", 5), "epochs", min_value=1)
    lr = _validate_float(config.get("lr", 1e-3), "lr", min_value=0.0, strict_min=True)
    optimizer_name = _validate_optimizer_name(config.get("optimizer", "adam"))
    weight_decay = _validate_float(config.get("weight_decay", 0.0), "weight_decay", min_value=0.0)
    momentum = _validate_float(config.get("momentum", 0.9), "momentum", min_value=0.0, max_value=1.0)
    mode = _validate_non_empty_str(config.get("mode", "tl"), "mode")
    frozen_bn_eval = _validate_bool(config.get("frozen_bn_eval", True), "frozen_bn_eval")

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = _validate_device(config.get("device", default_device))
    criterion = _validate_criterion(config.get("criterion", nn.CrossEntropyLoss()))

    run_dir = _validate_dir_path(
        config.get("run_dir", Path("runs") / f"densenet121_{mode}"),
        "run_dir",
    )
    ckpt_path = _validate_file_path(
        config.get("ckpt_path", Path("checkpoints") / f"densenet121_{mode}_best.pth"),
        "ckpt_path",
    )

    trainable_params = _get_trainable_params(net)
    optimizer = _build_optimizer(
        trainable_params=trainable_params,
        optimizer_name=optimizer_name,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    writer: SummaryWriter | None = None
    try:
        writer = SummaryWriter(log_dir=str(run_dir))

        for epoch in range(1, epochs + 1):
            train_metrics = train_one_epoch(
                model=net,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=dev,
                frozen_bn_eval=frozen_bn_eval,
            )
            val_metrics = evaluate_epoch(
                model=net,
                loader=val_loader,
                criterion=criterion,
                device=dev,
            )

            history["train_loss"].append(train_metrics["loss"])
            history["train_acc"].append(train_metrics["acc"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["acc"])

            writer.add_scalar("Loss/Train", train_metrics["loss"], epoch)
            writer.add_scalar("Loss/Validation", val_metrics["loss"], epoch)
            writer.add_scalar("Accuracy/Train", train_metrics["acc"] * 100.0, epoch)
            writer.add_scalar("Accuracy/Validation", val_metrics["acc"] * 100.0, epoch)

            is_better = val_metrics["acc"] > best_val_acc or (
                val_metrics["acc"] == best_val_acc and val_metrics["loss"] < best_val_loss
            )
            if is_better:
                best_val_acc = val_metrics["acc"]
                best_val_loss = val_metrics["loss"]
                best_epoch = epoch

                checkpoint = {
                    "epoch": epoch,
                    "val_acc": float(val_metrics["acc"]),
                    "val_loss": float(val_metrics["loss"]),
                    "train_acc": float(train_metrics["acc"]),
                    "train_loss": float(train_metrics["loss"]),
                    "mode": mode,
                    "optimizer": optimizer_name,
                    "lr": lr,
                    "model_state_dict": net.state_dict(),
                }
                torch.save(checkpoint, ckpt_path)

        writer.flush()
    finally:
        if writer is not None:
            writer.close()

    return {
        "history": history,
        "best_val_acc": float(best_val_acc),
        "best_epoch": best_epoch,
        "best_ckpt_path": ckpt_path,
    }
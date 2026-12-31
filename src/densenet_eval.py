"""Module 4: Tải Best Model, đánh giá Test Set, vẽ Confusion Matrix và xuất metrics JSON."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader


def _validate_model(model: object) -> nn.Module:
    if not isinstance(model, nn.Module):
        raise TypeError(
            f"model phải là torch.nn.Module, nhận được: {type(model).__name__}"
        )
    return model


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


def _validate_class_names(class_names: object) -> list[str]:
    if isinstance(class_names, (str, bytes)) or not isinstance(class_names, Sequence):
        raise TypeError(
            f"class_names phải là list/tuple chuỗi, nhận được: {type(class_names).__name__}"
        )
    cleaned: list[str] = []
    for item in class_names:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Mỗi phần tử trong class_names phải là chuỗi không rỗng.")
        cleaned.append(item.strip())
    if len(cleaned) < 2:
        raise ValueError(f"class_names phải có ít nhất 2 lớp, nhận được: {len(cleaned)}")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("class_names không được chứa tên lớp trùng lặp.")
    return cleaned


def _validate_existing_file(path_value: object, name: str) -> Path:
    if path_value is None or (isinstance(path_value, str) and not path_value.strip()):
        raise ValueError(f"{name} không được rỗng hoặc None.")
    if not isinstance(path_value, (str, Path)):
        raise TypeError(f"{name} phải là str hoặc Path, nhận được: {type(path_value).__name__}")
    resolved = Path(path_value).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Không tìm thấy file {name}: {resolved}")
    if resolved.is_dir():
        raise IsADirectoryError(f"{name} đang trỏ tới một thư mục, không phải file: {resolved}")
    return resolved


def _validate_output_file(path_value: object, name: str) -> Path:
    if path_value is None or (isinstance(path_value, str) and not path_value.strip()):
        raise ValueError(f"{name} không được rỗng hoặc None.")
    if not isinstance(path_value, (str, Path)):
        raise TypeError(f"{name} phải là str hoặc Path, nhận được: {type(path_value).__name__}")
    resolved = Path(path_value).resolve()
    if resolved.exists() and resolved.is_dir():
        raise IsADirectoryError(f"{name} đang trỏ tới một thư mục, không phải file: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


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


def _validate_top_k(top_k: object) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError(f"top_k phải là số nguyên (int), nhận được: {type(top_k).__name__}")
    if top_k < 1:
        raise ValueError(f"top_k phải >= 1, nhận được: {top_k}")
    return top_k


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


def _validate_cm_array(cm: object, num_classes: int) -> np.ndarray:
    if isinstance(cm, torch.Tensor):
        raw_arr = cm.detach().cpu().numpy()
    else:
        try:
            raw_arr = np.asarray(cm)
        except Exception as exc:
            raise TypeError(f"cm không thể chuyển sang mảng NumPy: {exc}") from exc

    if raw_arr.dtype == np.bool_ or not np.issubdtype(raw_arr.dtype, np.number):
        raise TypeError(f"cm phải chứa giá trị số, nhận được dtype: {raw_arr.dtype}")

    arr = raw_arr.astype(np.float64)
    if arr.ndim != 2 or arr.shape != (num_classes, num_classes):
        raise ValueError(
            f"cm phải có kích thước ({num_classes}, {num_classes}), nhận được: {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("cm không được chứa giá trị NaN hoặc Inf.")
    if (arr < 0).any():
        raise ValueError("cm không được chứa giá trị âm.")
    return arr


def _extract_top_errors(
    cm_array: np.ndarray,
    class_names: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Trích xuất các cặp (lớp thật, lớp dự đoán sai) xảy ra nhiều nhất."""
    errors: list[dict[str, Any]] = []
    row_sums = cm_array.sum(axis=1)
    num_classes = len(class_names)

    for true_idx in range(num_classes):
        row_total = int(row_sums[true_idx])
        for pred_idx in range(num_classes):
            if true_idx == pred_idx:
                continue
            count = int(cm_array[true_idx, pred_idx])
            if count > 0:
                pct = (100.0 * count / row_total) if row_total > 0 else 0.0
                errors.append(
                    {
                        "true_class": class_names[true_idx],
                        "predicted_class": class_names[pred_idx],
                        "count": count,
                        "pct_of_true_class": round(pct, 2),
                    }
                )

    errors.sort(
        key=lambda item: (-item["count"], item["true_class"], item["predicted_class"])
    )
    return errors[:top_k]


def _to_json_safe(obj: Any) -> Any:
    """Chuyển đổi đệ quy Path / NumPy scalar / ndarray sang kiểu JSON chuẩn và chặn NaN/Inf."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"results chứa giá trị số không hữu hạn (NaN/Inf): {obj}")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"results chứa giá trị số không hữu hạn (NaN/Inf): {val}")
        return val
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    raise TypeError(f"Không thể tuần tự hóa kiểu dữ liệu sang JSON: {type(obj).__name__}")


def load_best_checkpoint(
    model: nn.Module,
    ckpt_path: str | Path,
    device: torch.device | str,
) -> dict[str, Any]:
    """Tải Best Model checkpoint (weights_only=True) vào `model` và trả về metadata.

    Args:
        model: Kiến trúc PyTorch `nn.Module` khớp với trọng số đã lưu.
        ckpt_path: Đường dẫn tới file checkpoint `.pth`.
        device: Thiết bị đích (`"cuda"`, `"cpu"` hoặc `torch.device`).

    Returns:
        dict chứa metadata của checkpoint (không gồm `model_state_dict`) và `ckpt_path`.
    """
    net = _validate_model(model)
    resolved = _validate_existing_file(ckpt_path, "ckpt_path")
    dev = _validate_device(device)

    try:
        checkpoint = torch.load(resolved, map_location=dev, weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Không thể tải checkpoint '{resolved}': {exc}") from exc

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint phải có cấu trúc dict hợp lệ.")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint thiếu khóa bắt buộc 'model_state_dict'.")

    state_dict = checkpoint["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError("Khóa 'model_state_dict' trong checkpoint phải là dict.")

    try:
        net.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Trọng số trong '{resolved}' không khớp kiến trúc model: {exc}"
        ) from exc

    net.to(dev)
    net.eval()

    metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    metadata["ckpt_path"] = str(resolved)
    return metadata


def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device | str,
    class_names: Sequence[str],
    top_k: int = 5,
) -> dict[str, Any]:
    """Đánh giá mô hình trên Test Set, tính đủ metrics và phân tích cặp lớp nhầm lẫn.

    Returns:
        dict gồm: accuracy, precision_macro, recall_macro, f1_macro,
        precision_weighted, recall_weighted, f1_weighted, per_class,
        classification_report_text, confusion_matrix, top_errors,
        num_samples, class_names.
    """
    net = _validate_model(model)
    loader = _validate_loader(test_loader, "test_loader")
    dev = _validate_device(device)
    classes = _validate_class_names(class_names)
    k = _validate_top_k(top_k)
    num_classes = len(classes)

    net.to(dev)
    net.eval()

    non_blocking = dev.type == "cuda"
    y_true_chunks: list[np.ndarray] = []
    y_pred_chunks: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            inputs, targets = _unpack_batch(batch)
            batch_size = int(targets.size(0))
            if batch_size == 0:
                continue

            if targets.is_floating_point() or targets.is_complex() or targets.dtype == torch.bool:
                raise TypeError(
                    f"targets phải có kiểu số nguyên (int/long), nhận được: {targets.dtype}"
                )
            if targets.ndim != 1:
                raise ValueError(
                    f"targets phải là tensor 1 chiều [batch_size], nhận được shape: {tuple(targets.shape)}"
                )
            targets_long = targets.long()
            min_label = int(targets_long.min().item())
            max_label = int(targets_long.max().item())
            if min_label < 0 or max_label >= num_classes:
                raise ValueError(
                    f"Nhãn targets phải nằm trong [0, {num_classes - 1}], nhận được miền [{min_label}, {max_label}]."
                )

            inputs = inputs.to(dev, non_blocking=non_blocking)
            outputs = net(inputs)
            if not isinstance(outputs, torch.Tensor):
                raise TypeError(
                    f"Đầu ra của model phải là torch.Tensor, nhận được: {type(outputs).__name__}"
                )
            if outputs.ndim != 2 or outputs.size(0) != batch_size or outputs.size(1) != num_classes:
                raise ValueError(
                    f"Logits đầu ra phải có shape ({batch_size}, {num_classes}), nhận được: {tuple(outputs.shape)}"
                )
            if not torch.isfinite(outputs).all():
                raise RuntimeError("Logits đầu ra chứa giá trị không hữu hạn (NaN/Inf).")

            preds = outputs.argmax(dim=1).detach().cpu().numpy()
            y_pred_chunks.append(preds)
            y_true_chunks.append(targets_long.detach().cpu().numpy())

    if not y_true_chunks:
        raise ValueError("test_loader không chứa mẫu dữ liệu nào.")

    y_true = np.concatenate(y_true_chunks, axis=0)
    y_pred = np.concatenate(y_pred_chunks, axis=0)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=classes,
        zero_division=0,
    )

    per_class = {
        cls_name: {
            "precision": float(report_dict[cls_name]["precision"]),
            "recall": float(report_dict[cls_name]["recall"]),
            "f1_score": float(report_dict[cls_name]["f1-score"]),
            "support": int(report_dict[cls_name]["support"]),
        }
        for cls_name in classes
    }

    top_errors = _extract_top_errors(cm.astype(np.float64), classes, top_k=k)

    return {
        "accuracy": acc,
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f1_weighted),
        "per_class": per_class,
        "classification_report_text": report_text,
        "confusion_matrix": cm.astype(int).tolist(),
        "top_errors": top_errors,
        "num_samples": int(y_true.size),
        "class_names": classes,
    }


def plot_confusion_matrix(
    cm: Any,
    class_names: Sequence[str],
    save_path: str | Path,
    title: str = "Confusion Matrix",
    normalize: bool = False,
) -> Path:
    """Vẽ và lưu ảnh Confusion Matrix rõ nhãn 10 lớp bằng backend Agg (không mở GUI)."""
    classes = _validate_class_names(class_names)
    cm_array = _validate_cm_array(cm, num_classes=len(classes))
    resolved_save_path = _validate_output_file(save_path, "save_path")

    if not isinstance(title, str):
        raise TypeError(f"title phải là chuỗi (str), nhận được: {type(title).__name__}")
    if not isinstance(normalize, bool):
        raise TypeError(f"normalize phải là kiểu bool, nhận được: {type(normalize).__name__}")

    if normalize:
        row_sums = cm_array.sum(axis=1, keepdims=True)
        plot_data = np.divide(
            cm_array,
            row_sums,
            out=np.zeros_like(cm_array, dtype=np.float64),
            where=row_sums != 0,
        )
        vmin, vmax, thresh = 0.0, 1.0, 0.5
    else:
        plot_data = cm_array
        vmin, vmax = 0.0, float(plot_data.max()) if plot_data.max() > 0 else 1.0
        thresh = vmax / 2.0

    num_classes = len(classes)
    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    try:
        im = ax.imshow(plot_data, interpolation="nearest", cmap="Blues", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set(
            xticks=np.arange(num_classes),
            yticks=np.arange(num_classes),
            xticklabels=classes,
            yticklabels=classes,
            title=title,
            ylabel="True Label",
            xlabel="Predicted Label",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        for i in range(num_classes):
            for j in range(num_classes):
                val = float(plot_data[i, j])
                if normalize:
                    label_text = f"{val:.2f}"
                elif val.is_integer():
                    label_text = f"{int(val)}"
                else:
                    label_text = f"{val:.1f}"
                text_color = "white" if val > thresh else "black"
                ax.text(
                    j,
                    i,
                    label_text,
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                )

        fig.tight_layout()
        fig.savefig(resolved_save_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return resolved_save_path


def export_metrics(results: dict[str, Any], output_path: str | Path) -> Path:
    """Xuất dictionary kết quả đánh giá ra file JSON (UTF-8, chặn giá trị NaN/Inf)."""
    if not isinstance(results, dict):
        raise TypeError(f"results phải là dict, nhận được: {type(results).__name__}")
    resolved_output_path = _validate_output_file(output_path, "output_path")

    safe_payload = _to_json_safe(results)
    serialized = json.dumps(safe_payload, indent=2, ensure_ascii=False, allow_nan=False)
    resolved_output_path.write_text(serialized, encoding="utf-8")
    return resolved_output_path
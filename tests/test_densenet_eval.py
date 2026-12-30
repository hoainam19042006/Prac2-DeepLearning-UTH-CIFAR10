"""Unit tests (5 nhóm chuẩn + metrics/error analysis) cho Module 4: src/densenet_eval.py."""

import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.densenet_env import setup_environment
from src.densenet_eval import (
    evaluate_test_set,
    export_metrics,
    load_best_checkpoint,
    plot_confusion_matrix,
)
from src.densenet_model import build_densenet121
from src.densenet_trainer import fit_model


# 1. NORMAL CASES
def test_load_best_checkpoint_normal(tmp_path: Path) -> None:
    torch.manual_seed(42)
    src_model = nn.Linear(8, 3)
    ckpt_path = tmp_path / "best.pth"
    torch.save(
        {
            "epoch": 4,
            "val_acc": 0.875,
            "val_loss": 0.35,
            "mode": "ft",
            "optimizer": "adam",
            "lr": 1e-4,
            "model_state_dict": src_model.state_dict(),
        },
        ckpt_path,
    )

    dst_model = nn.Linear(8, 3)
    dst_model.train()
    meta = load_best_checkpoint(dst_model, ckpt_path, device="cpu")

    assert "model_state_dict" not in meta
    assert meta["epoch"] == 4
    assert meta["val_acc"] == pytest.approx(0.875)
    assert meta["mode"] == "ft"
    assert meta["ckpt_path"] == str(ckpt_path.resolve())
    assert dst_model.training is False
    assert torch.equal(src_model.weight, dst_model.weight)
    assert torch.equal(src_model.bias, dst_model.bias)


def test_evaluate_test_set_normal_exact_metrics() -> None:
    # 4 mẫu, 3 lớp: (0->0), (0->1), (1->1), (2->2)
    logits = torch.tensor(
        [
            [5.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [0.0, 5.0, 0.0],
            [0.0, 0.0, 5.0],
        ]
    )
    targets = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    loader = DataLoader(TensorDataset(logits, targets), batch_size=2)
    class_names = ["cat", "dog", "bird"]

    results = evaluate_test_set(nn.Identity(), loader, device="cpu", class_names=class_names)

    assert results["accuracy"] == pytest.approx(0.75)
    assert results["precision_macro"] == pytest.approx(2.5 / 3.0)
    assert results["recall_macro"] == pytest.approx(2.5 / 3.0)
    assert results["f1_macro"] == pytest.approx(7.0 / 9.0)
    assert results["precision_weighted"] == pytest.approx(0.875)
    assert results["recall_weighted"] == pytest.approx(0.75)
    assert results["f1_weighted"] == pytest.approx(0.75)
    assert results["num_samples"] == 4
    assert results["class_names"] == class_names
    assert results["confusion_matrix"] == [
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]
    assert results["per_class"]["cat"]["support"] == 2
    assert results["per_class"]["dog"]["precision"] == pytest.approx(0.5)
    assert results["per_class"]["bird"]["f1_score"] == pytest.approx(1.0)
    assert isinstance(results["classification_report_text"], str)
    assert "cat" in results["classification_report_text"]
    assert results["top_errors"] == [
        {
            "true_class": "cat",
            "predicted_class": "dog",
            "count": 1,
            "pct_of_true_class": 50.0,
        }
    ]


@pytest.mark.parametrize("normalize", [False, True])
def test_plot_confusion_matrix_saves_png(tmp_path: Path, normalize: bool) -> None:
    cm = np.array([[8, 2, 0], [1, 7, 2], [0, 1, 9]])
    save_path = tmp_path / "report" / f"cm_{normalize}.png"

    out_path = plot_confusion_matrix(
        cm=cm,
        class_names=["cat", "dog", "bird"],
        save_path=save_path,
        title="Test CM",
        normalize=normalize,
    )

    assert matplotlib.get_backend().lower() == "agg"
    assert out_path == save_path.resolve()
    assert out_path.is_file()
    raw = out_path.read_bytes()
    assert raw.startswith(b"\x89PNG")
    assert len(raw) > 1000


def test_export_metrics_normal_roundtrip(tmp_path: Path) -> None:
    payload = {
        "accuracy": np.float32(0.85),
        "num_samples": np.int64(100),
        "cm": np.array([[50, 5], [10, 35]]),
        "path": tmp_path / "plot.png",
        "note": "Kết quả thử nghiệm DenseNet121",
    }
    output_path = tmp_path / "report" / "metrics.json"

    saved = export_metrics(payload, output_path)
    assert saved == output_path.resolve()
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["accuracy"] == pytest.approx(0.85, abs=1e-6)
    assert loaded["num_samples"] == 100
    assert loaded["cm"] == [[50, 5], [10, 35]]
    assert loaded["path"] == str(tmp_path / "plot.png")
    assert loaded["note"] == "Kết quả thử nghiệm DenseNet121"


# 2. INVALID INPUT CASES
def test_load_checkpoint_invalid_inputs(tmp_path: Path) -> None:
    model = nn.Linear(4, 2)
    ckpt = tmp_path / "dummy.pth"
    torch.save({"model_state_dict": model.state_dict()}, ckpt)

    with pytest.raises(TypeError, match="model phải là torch.nn.Module"):
        load_best_checkpoint("bad", ckpt, "cpu")  # type: ignore[arg-type]

    for bad_path in ("", "   ", None):
        with pytest.raises(ValueError, match="ckpt_path không được rỗng"):
            load_best_checkpoint(model, bad_path, "cpu")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="device không hợp lệ"):
        load_best_checkpoint(model, ckpt, "unknown_device")


@pytest.mark.parametrize(
    "bad_classes",
    [
        [],
        ["only_one"],
        ["cat", "cat"],
        ["cat", "   "],
    ],
)
def test_evaluate_invalid_class_names_value(bad_classes: list[str]) -> None:
    loader = DataLoader(TensorDataset(torch.randn(2, 2), torch.tensor([0, 1])))
    with pytest.raises(ValueError, match="class_names"):
        evaluate_test_set(nn.Identity(), loader, "cpu", bad_classes)


@pytest.mark.parametrize("bad_classes", ["ab", 123, None])
def test_evaluate_invalid_class_names_type(bad_classes) -> None:
    loader = DataLoader(TensorDataset(torch.randn(2, 2), torch.tensor([0, 1])))
    with pytest.raises(TypeError, match="class_names"):
        evaluate_test_set(nn.Identity(), loader, "cpu", bad_classes)


@pytest.mark.parametrize("bad_k", [0, -2])
def test_evaluate_invalid_top_k_value(bad_k: int) -> None:
    loader = DataLoader(TensorDataset(torch.randn(2, 2), torch.tensor([0, 1])))
    with pytest.raises(ValueError, match="top_k phải >= 1"):
        evaluate_test_set(nn.Identity(), loader, "cpu", ["a", "b"], top_k=bad_k)


@pytest.mark.parametrize("bad_k", [True, 1.5, "3"])
def test_evaluate_invalid_top_k_type(bad_k) -> None:
    loader = DataLoader(TensorDataset(torch.randn(2, 2), torch.tensor([0, 1])))
    with pytest.raises(TypeError, match="top_k phải là số nguyên"):
        evaluate_test_set(nn.Identity(), loader, "cpu", ["a", "b"], top_k=bad_k)


@pytest.mark.parametrize(
    "bad_cm",
    [
        np.array([1, 2, 3]),
        np.array([[1, 2, 3], [4, 5, 6]]),
        np.array([[1, 0], [0, 1]]),  # Sai so với 3 class_names
        np.array([[-1, 1, 0], [0, 1, 0], [0, 0, 1]]),
        np.array([[np.nan, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ],
)
def test_plot_cm_invalid_shape_and_values(tmp_path: Path, bad_cm: np.ndarray) -> None:
    with pytest.raises(ValueError, match="cm"):
        plot_confusion_matrix(bad_cm, ["a", "b", "c"], tmp_path / "cm.png")


def test_plot_cm_invalid_dtypes_and_flags(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="cm phải chứa giá trị số"):
        plot_confusion_matrix([[True, False], [False, True]], ["a", "b"], tmp_path / "cm.png")

    with pytest.raises(TypeError, match="normalize phải là kiểu bool"):
        plot_confusion_matrix([[1, 0], [0, 1]], ["a", "b"], tmp_path / "cm.png", normalize=1)  # type: ignore[arg-type]


def test_export_metrics_invalid_inputs(tmp_path: Path) -> None:
    existing_dir = tmp_path / "folder"
    existing_dir.mkdir()

    with pytest.raises(TypeError, match="results phải là dict"):
        export_metrics(["not-dict"], tmp_path / "m.json")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="output_path không được rỗng"):
        export_metrics({"ok": 1}, "   ")

    with pytest.raises(IsADirectoryError):
        export_metrics({"ok": 1}, existing_dir)

    with pytest.raises(ValueError, match="NaN/Inf"):
        export_metrics({"acc": float("nan")}, tmp_path / "nan.json")

    with pytest.raises(ValueError, match="NaN/Inf"):
        export_metrics({"acc": float("inf")}, tmp_path / "inf.json")

    with pytest.raises(TypeError, match="Không thể tuần tự hóa"):
        export_metrics({"bad": object()}, tmp_path / "obj.json")


# 3. EDGE CASES
def test_edge_perfect_predictions_no_errors() -> None:
    logits = torch.tensor([[5.0, 0.0], [0.0, 5.0]])
    targets = torch.tensor([0, 1])
    loader = DataLoader(TensorDataset(logits, targets), batch_size=2)
    results = evaluate_test_set(nn.Identity(), loader, "cpu", ["a", "b"])
    assert results["accuracy"] == pytest.approx(1.0)
    assert results["top_errors"] == []


def test_edge_missing_classes_in_loader() -> None:
    logits = torch.tensor([[5.0, 0.0, 0.0], [4.0, 1.0, 0.0]])
    targets = torch.tensor([0, 0])
    loader = DataLoader(TensorDataset(logits, targets), batch_size=2)
    results = evaluate_test_set(nn.Identity(), loader, "cpu", ["a", "b", "c"])
    assert np.array(results["confusion_matrix"]).shape == (3, 3)
    assert results["per_class"]["b"]["support"] == 0
    assert results["per_class"]["c"]["support"] == 0


def test_edge_plot_cm_normalize_zero_row_and_all_zeros(tmp_path: Path) -> None:
    zero_row_cm = [[0, 0, 0], [1, 2, 0], [0, 0, 3]]
    all_zero_cm = [[0, 0], [0, 0]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        p1 = plot_confusion_matrix(zero_row_cm, ["a", "b", "c"], tmp_path / "z1.png", normalize=True)
        p2 = plot_confusion_matrix(all_zero_cm, ["a", "b"], tmp_path / "z2.png", normalize=True)
    assert p1.is_file() and p2.is_file()
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_edge_top_k_limits_and_sorts_errors() -> None:
    # Tạo 3 cặp nhầm lẫn: (0->1: 3 lần), (1->2: 2 lần), (2->0: 1 lần)
    logits = torch.tensor(
        [
            [0.0, 5.0, 0.0],
            [0.0, 5.0, 0.0],
            [0.0, 5.0, 0.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 5.0],
            [5.0, 0.0, 0.0],
        ]
    )
    targets = torch.tensor([0, 0, 0, 1, 1, 2])
    loader = DataLoader(TensorDataset(logits, targets), batch_size=3)
    res = evaluate_test_set(nn.Identity(), loader, "cpu", ["a", "b", "c"], top_k=2)
    assert len(res["top_errors"]) == 2
    assert res["top_errors"][0]["count"] == 3
    assert res["top_errors"][1]["count"] == 2


def test_edge_export_empty_dict(tmp_path: Path) -> None:
    out = export_metrics({}, tmp_path / "empty.json")
    assert json.loads(out.read_text(encoding="utf-8")) == {}


# 4. FAILURE CASES
def test_failure_missing_and_directory_checkpoint(tmp_path: Path) -> None:
    model = nn.Linear(4, 2)
    with pytest.raises(FileNotFoundError):
        load_best_checkpoint(model, tmp_path / "missing.pth", "cpu")
    with pytest.raises(IsADirectoryError):
        load_best_checkpoint(model, tmp_path, "cpu")


def test_failure_corrupted_and_invalid_checkpoint(tmp_path: Path) -> None:
    model = nn.Linear(4, 2)
    corrupted = tmp_path / "corrupt.pth"
    corrupted.write_bytes(b"not-a-valid-pytorch-checkpoint")
    with pytest.raises(RuntimeError, match="Không thể tải checkpoint"):
        load_best_checkpoint(model, corrupted, "cpu")

    not_dict = tmp_path / "list.pth"
    torch.save([1, 2, 3], not_dict)
    with pytest.raises(ValueError, match="dict hợp lệ"):
        load_best_checkpoint(model, not_dict, "cpu")

    missing_key = tmp_path / "missing_key.pth"
    torch.save({"epoch": 1}, missing_key)
    with pytest.raises(ValueError, match="model_state_dict"):
        load_best_checkpoint(model, missing_key, "cpu")


def test_failure_mismatched_state_dict(tmp_path: Path) -> None:
    ckpt = tmp_path / "wrong_shape.pth"
    torch.save({"model_state_dict": nn.Linear(4, 2).state_dict()}, ckpt)
    with pytest.raises(RuntimeError, match="không khớp kiến trúc"):
        load_best_checkpoint(nn.Linear(8, 3), ckpt, "cpu")


def test_failure_empty_loader_and_bad_tensors() -> None:
    empty_loader = DataLoader(TensorDataset(torch.empty(0, 2), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="test_loader đang rỗng"):
        evaluate_test_set(nn.Identity(), empty_loader, "cpu", ["a", "b"])

    float_target_loader = DataLoader(TensorDataset(torch.randn(2, 2), torch.tensor([0.0, 1.0])))
    with pytest.raises(TypeError, match="số nguyên"):
        evaluate_test_set(nn.Identity(), float_target_loader, "cpu", ["a", "b"])

    oob_target_loader = DataLoader(TensorDataset(torch.randn(2, 2), torch.tensor([0, 2])))
    with pytest.raises(ValueError, match="miền"):
        evaluate_test_set(nn.Identity(), oob_target_loader, "cpu", ["a", "b"])

    wrong_dim_loader = DataLoader(TensorDataset(torch.randn(2, 4), torch.tensor([0, 1])))
    with pytest.raises(ValueError, match="Logits đầu ra phải có shape"):
        evaluate_test_set(nn.Identity(), wrong_dim_loader, "cpu", ["a", "b"])

    nan_loader = DataLoader(
        TensorDataset(torch.tensor([[float("nan"), 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))
    )
    with pytest.raises(RuntimeError, match="NaN/Inf"):
        evaluate_test_set(nn.Identity(), nan_loader, "cpu", ["a", "b"])


def test_failure_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loader = DataLoader(TensorDataset(torch.randn(2, 2), torch.tensor([0, 1])))
    with pytest.raises(RuntimeError, match="không có CUDA khả dụng"):
        evaluate_test_set(nn.Identity(), loader, "cuda", ["a", "b"])


def test_failure_plot_save_path_is_directory(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        plot_confusion_matrix([[1, 0], [0, 1]], ["a", "b"], tmp_path)


# 5. INTEGRATION TEST (Module 0 + Module 2 + Module 3 + Module 4)
def test_integration_env_model_trainer_eval(tmp_path: Path) -> None:
    env = setup_environment(seed=42, base_dir=tmp_path)
    class_names = [f"cls_{i}" for i in range(10)]
    model = build_densenet121(mode="tl", num_classes=10, pretrained=False)

    x = torch.randn(4, 3, 224, 224)
    y = torch.tensor([0, 2, 5, 9])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)

    train_result = fit_model(
        model=model,
        train_loader=loader,
        val_loader=loader,
        config={
            "epochs": 1,
            "lr": 1e-3,
            "optimizer": "adam",
            "mode": "tl",
            "device": env["device"],
            "run_dir": env["paths"]["runs"] / "int_eval",
            "ckpt_path": env["paths"]["checkpoints"] / "int_eval_best.pth",
        },
    )

    fresh_model = build_densenet121(mode="tl", num_classes=10, pretrained=False)
    meta = load_best_checkpoint(fresh_model, train_result["best_ckpt_path"], env["device"])
    assert meta["mode"] == "tl"

    metrics = evaluate_test_set(fresh_model, loader, env["device"], class_names)
    cm_path = plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        env["paths"]["report"] / "int_cm.png",
        title="Integration CM",
    )
    json_path = export_metrics(
        {"checkpoint": meta, "test_metrics": metrics},
        env["paths"]["report"] / "int_results.json",
    )

    assert cm_path.is_file()
    assert json_path.is_file()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["test_metrics"]["num_samples"] == 4
    assert len(parsed["test_metrics"]["confusion_matrix"]) == 10
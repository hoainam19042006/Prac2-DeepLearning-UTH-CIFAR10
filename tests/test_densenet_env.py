"""Unit tests (5 nhóm chuẩn) cho Module 0: src/densenet_env.py."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.densenet_env import REQUIRED_DIRS, setup_environment


# 1. NORMAL CASES
def test_setup_environment_normal(tmp_path: Path) -> None:
    env = setup_environment(seed=42, base_dir=tmp_path)

    assert set(env.keys()) == {"device", "seed", "paths"}
    assert isinstance(env["device"], torch.device)
    assert env["seed"] == 42
    for name in REQUIRED_DIRS:
        assert name in env["paths"]
        assert isinstance(env["paths"][name], Path)
        assert env["paths"][name].is_dir()


# 2. INVALID INPUT CASES
@pytest.mark.parametrize("bad_seed", [-1, -42])
def test_setup_environment_negative_seed(tmp_path: Path, bad_seed: int) -> None:
    with pytest.raises(ValueError, match="seed phải >= 0"):
        setup_environment(seed=bad_seed, base_dir=tmp_path)


@pytest.mark.parametrize("bad_type", [3.14, "42", True, None])
def test_setup_environment_invalid_seed_type(tmp_path: Path, bad_type) -> None:
    with pytest.raises(TypeError, match="seed phải là số nguyên"):
        setup_environment(seed=bad_type, base_dir=tmp_path)


@pytest.mark.parametrize("bad_dir", ["", "   ", None])
def test_setup_environment_empty_base_dir(bad_dir) -> None:
    with pytest.raises(ValueError, match="base_dir không được rỗng"):
        setup_environment(seed=42, base_dir=bad_dir)


# 3. EDGE CASES
def test_setup_environment_seed_zero(tmp_path: Path) -> None:
    env = setup_environment(seed=0, base_dir=tmp_path)
    assert env["seed"] == 0


def test_setup_environment_idempotent_with_existing_files(tmp_path: Path) -> None:
    env1 = setup_environment(seed=42, base_dir=tmp_path)
    marker = env1["paths"]["report"] / "keep.txt"
    marker.write_text("ok", encoding="utf-8")

    env2 = setup_environment(seed=42, base_dir=tmp_path)
    assert env2["paths"]["report"] == env1["paths"]["report"]
    assert marker.read_text(encoding="utf-8") == "ok"


# 4. FAILURE CASES
def test_setup_environment_base_dir_is_file(tmp_path: Path) -> None:
    fake_file = tmp_path / "not_a_dir.txt"
    fake_file.write_text("hello", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        setup_environment(seed=42, base_dir=fake_file)


def test_setup_environment_permission_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny_mkdir(*args, **kwargs):
        raise PermissionError("Access denied")

    monkeypatch.setattr(Path, "mkdir", _deny_mkdir)
    with pytest.raises(PermissionError, match="Access denied"):
        setup_environment(seed=42, base_dir=tmp_path)


# 5. INTEGRATION TEST (Tái lập kết quả + tương thích device + ghi file)
def test_setup_environment_integration_reproducibility(tmp_path: Path) -> None:
    env1 = setup_environment(seed=42, base_dir=tmp_path)
    t1 = torch.rand(4, device=env1["device"]).cpu()
    n1 = np.random.rand(4)

    env2 = setup_environment(seed=42, base_dir=tmp_path)
    t2 = torch.rand(4, device=env2["device"]).cpu()
    n2 = np.random.rand(4)

    assert torch.equal(t1, t2)
    assert np.array_equal(n1, n2)

    ckpt_file = env2["paths"]["checkpoints"] / "dummy.txt"
    ckpt_file.write_text("saved", encoding="utf-8")
    assert ckpt_file.exists()
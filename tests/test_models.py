from __future__ import annotations

from pathlib import Path

import pytest
import torch

from models import get_model
from models.base import BaseGeometryModel
from models.mvcnn import MVCNN
from models.yolo_geometry import YOLOGeometry


# ---------------------------------------------------------------------------
# Registry / factory
# ---------------------------------------------------------------------------

def test_get_model_mvcnn_returns_correct_type() -> None:
    model = get_model("mvcnn", num_classes=5)
    assert isinstance(model, MVCNN)
    assert model.num_classes == 5


def test_get_model_yolo_returns_correct_type() -> None:
    model = get_model("yolo", num_classes=5)
    assert isinstance(model, YOLOGeometry)
    assert model.num_classes == 5


def test_get_model_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        get_model("resnet999")


def test_get_model_custom_pt_file(tmp_path: Path) -> None:
    """Loading a .pt file that contains a BaseGeometryModel should succeed."""
    model = MVCNN(num_classes=3)
    pt_path = tmp_path / "custom.pt"
    torch.save(model, pt_path)
    loaded = get_model(str(pt_path), num_classes=3)
    assert isinstance(loaded, MVCNN)


def test_get_model_custom_pt_wrong_type_raises(tmp_path: Path) -> None:
    pt_path = tmp_path / "bad.pt"
    torch.save({"not": "a model"}, pt_path)
    with pytest.raises(ValueError, match="not a BaseGeometryModel"):
        get_model(str(pt_path))


# ---------------------------------------------------------------------------
# MVCNN forward pass
# ---------------------------------------------------------------------------

def test_mvcnn_forward_12_views() -> None:
    model = MVCNN(num_classes=10)
    model.eval()
    x = torch.randn(12, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 10)


def test_mvcnn_forward_single_view() -> None:
    model = MVCNN(num_classes=10)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 10)


def test_mvcnn_forward_different_view_counts_same_output_shape() -> None:
    model = MVCNN(num_classes=5)
    model.eval()
    for n in [1, 4, 12]:
        x = torch.randn(n, 3, 64, 64)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 5), f"Failed for n_views={n}"


def test_mvcnn_view_pooling_sensitivity() -> None:
    """Different view sets should produce different logits (sanity check on pooling)."""
    model = MVCNN(num_classes=5)
    model.eval()
    x1 = torch.randn(4, 3, 64, 64)
    x2 = torch.randn(4, 3, 64, 64)
    with torch.no_grad():
        o1 = model(x1)
        o2 = model(x2)
    assert not torch.allclose(o1, o2)


# ---------------------------------------------------------------------------
# YOLOGeometry forward pass
# ---------------------------------------------------------------------------

def test_yolo_forward_shape() -> None:
    model = YOLOGeometry(num_classes=10)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 10)


def test_yolo_forward_small_image() -> None:
    model = YOLOGeometry(num_classes=5)
    model.eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 5)


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def test_load_weights_file_not_found(tmp_path: Path) -> None:
    model = MVCNN(num_classes=5)
    with pytest.raises(FileNotFoundError):
        model.load_weights(tmp_path / "missing.pt")


def test_load_weights_from_state_dict(tmp_path: Path) -> None:
    model_a = MVCNN(num_classes=5)
    model_b = MVCNN(num_classes=5)
    weights_path = tmp_path / "weights.pt"
    torch.save(model_a.state_dict(), weights_path)
    model_b.load_weights(weights_path)

    for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.allclose(p_a, p_b)

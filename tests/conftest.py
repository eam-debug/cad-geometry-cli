from __future__ import annotations

import struct
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import trimesh

from inference.formatter import InferenceResult
from models.base import BaseGeometryModel


@pytest.fixture
def simple_mesh() -> trimesh.Trimesh:
    """A tetrahedron — the simplest closed manifold solid.

    Suitable for renderer, voxelizer, validator, and loader tests without
    touching the filesystem.
    """
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [0.5, 0.5, 1.0],
    ])
    faces = np.array([
        [0, 2, 1],
        [0, 1, 3],
        [0, 3, 2],
        [1, 2, 3],
    ])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=True)


@pytest.fixture
def sample_stl_path(tmp_path: Path, simple_mesh: trimesh.Trimesh) -> Path:
    """Write the tetrahedron mesh to a temporary .stl file."""
    path = tmp_path / "sample.stl"
    simple_mesh.export(str(path))
    return path


@pytest.fixture
def sample_obj_path(tmp_path: Path, simple_mesh: trimesh.Trimesh) -> Path:
    """Write the tetrahedron mesh to a temporary .obj file."""
    path = tmp_path / "sample.obj"
    simple_mesh.export(str(path))
    return path


@pytest.fixture
def mock_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Monkeypatch models.get_model to return a fixed-output dummy model.

    The dummy model always returns zeros of shape (1, num_classes),
    making integration tests fast and deterministic.
    """
    import models as models_module

    class _FixedModel(BaseGeometryModel):
        def __init__(self, num_classes: int = 10, **kwargs: object) -> None:
            super().__init__()
            self.num_classes = num_classes
            self._dummy = torch.nn.Linear(1, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(1, self.num_classes)

    original_get_model = models_module.get_model

    def _patched_get_model(
        name: str,
        num_classes: int = 10,
        pretrained_weights: object = None,
        **kwargs: object,
    ) -> BaseGeometryModel:
        return _FixedModel(num_classes=num_classes)

    monkeypatch.setattr(models_module, "get_model", _patched_get_model)
    # Also patch the import inside pipeline.py
    import inference.pipeline as pipeline_module
    monkeypatch.setattr(pipeline_module, "get_model", _patched_get_model)


@pytest.fixture
def sample_result() -> InferenceResult:
    """A pre-built InferenceResult for formatter tests."""
    return InferenceResult(
        predicted_class="cube",
        predicted_index=0,
        confidence=0.80,
        all_scores={"cube": 0.80, "sphere": 0.15, "cylinder": 0.05},
        model_name="mvcnn",
        input_path="model.stl",
    )

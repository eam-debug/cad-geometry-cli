from __future__ import annotations

from pathlib import Path

import pytest
import trimesh

from preprocessing.loader import load_mesh, SUPPORTED_FORMATS


def test_load_stl_returns_trimesh(sample_stl_path: Path) -> None:
    mesh = load_mesh(sample_stl_path)
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0


def test_load_obj_returns_trimesh(sample_obj_path: Path) -> None:
    mesh = load_mesh(sample_obj_path)
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.vertices) > 0


def test_load_accepts_path_string(sample_stl_path: Path) -> None:
    mesh = load_mesh(str(sample_stl_path))
    assert isinstance(mesh, trimesh.Trimesh)


def test_load_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="File not found"):
        load_mesh(tmp_path / "nonexistent.stl")


def test_load_raises_on_unsupported_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "model.abc"
    bad_file.write_text("dummy content")
    with pytest.raises(ValueError, match="Unsupported format"):
        load_mesh(bad_file)


def test_load_step_raises_without_pythonocc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """STEP loading raises RuntimeError with an install hint when pythonocc-core is absent."""
    import sys
    # Remove OCC from sys.modules to simulate absent pythonocc-core
    monkeypatch.setitem(sys.modules, "OCC", None)
    monkeypatch.setitem(sys.modules, "OCC.Core", None)
    monkeypatch.setitem(sys.modules, "OCC.Core.STEPControl", None)

    step_file = tmp_path / "model.step"
    step_file.write_text("dummy step content")

    with pytest.raises(RuntimeError, match="pythonocc-core"):
        load_mesh(step_file)


def test_supported_formats_includes_expected() -> None:
    assert ".stl" in SUPPORTED_FORMATS
    assert ".obj" in SUPPORTED_FORMATS
    assert ".step" in SUPPORTED_FORMATS
    assert ".stp" in SUPPORTED_FORMATS

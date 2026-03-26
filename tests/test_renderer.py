from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from preprocessing.renderer import render_views
from preprocessing.validator import normalize_mesh


def test_render_views_returns_correct_count(simple_mesh: trimesh.Trimesh) -> None:
    mesh = normalize_mesh(simple_mesh)
    views = render_views(mesh, n_views=4, image_size=64)
    assert len(views) == 4


def test_render_views_caps_at_max(simple_mesh: trimesh.Trimesh) -> None:
    mesh = normalize_mesh(simple_mesh)
    views = render_views(mesh, n_views=100, image_size=32)
    assert len(views) <= 12


def test_render_views_correct_shape(simple_mesh: trimesh.Trimesh) -> None:
    mesh = normalize_mesh(simple_mesh)
    views = render_views(mesh, n_views=2, image_size=64)
    for view in views:
        assert view.shape == (64, 64, 3)
        assert view.dtype == np.uint8


def test_render_views_non_zero_pixels(simple_mesh: trimesh.Trimesh) -> None:
    """Rendered views should not be all-white (background only)."""
    mesh = normalize_mesh(simple_mesh)
    views = render_views(mesh, n_views=1, image_size=64)
    # At least some pixels should differ from the background
    assert not np.all(views[0] == views[0][0, 0])


def test_render_views_saves_to_disk(simple_mesh: trimesh.Trimesh, tmp_path: Path) -> None:
    mesh = normalize_mesh(simple_mesh)
    render_views(mesh, n_views=3, image_size=32, save_dir=tmp_path)
    saved = sorted(tmp_path.glob("view_*.png"))
    assert len(saved) == 3


def test_render_views_creates_save_dir(simple_mesh: trimesh.Trimesh, tmp_path: Path) -> None:
    mesh = normalize_mesh(simple_mesh)
    new_dir = tmp_path / "renders" / "subdir"
    render_views(mesh, n_views=1, image_size=32, save_dir=new_dir)
    assert new_dir.exists()
    assert len(list(new_dir.glob("*.png"))) == 1

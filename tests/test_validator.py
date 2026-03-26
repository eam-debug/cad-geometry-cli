from __future__ import annotations

import numpy as np
import pytest
import trimesh

from preprocessing.validator import validate_mesh, normalize_mesh


def test_validate_accepts_valid_mesh(simple_mesh: trimesh.Trimesh) -> None:
    validate_mesh(simple_mesh)  # should not raise


def test_validate_raises_on_empty_vertices() -> None:
    empty = trimesh.Trimesh()
    with pytest.raises(ValueError, match="degenerate"):
        validate_mesh(empty)


def test_validate_raises_on_zero_volume_bbox(tmp_path) -> None:
    # All vertices at the same point → zero bounding box in all axes
    verts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    degenerate = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    with pytest.raises(ValueError, match="zero volume"):
        validate_mesh(degenerate)


def test_normalize_centers_at_origin(simple_mesh: trimesh.Trimesh) -> None:
    normalized = normalize_mesh(simple_mesh)
    np.testing.assert_allclose(normalized.centroid, 0.0, atol=1e-6)


def test_normalize_scales_to_unit_bbox(simple_mesh: trimesh.Trimesh) -> None:
    normalized = normalize_mesh(simple_mesh)
    assert normalized.bounding_box.extents.max() == pytest.approx(1.0, abs=1e-6)


def test_normalize_does_not_mutate_input(simple_mesh: trimesh.Trimesh) -> None:
    original_vertices = simple_mesh.vertices.copy()
    normalize_mesh(simple_mesh)
    np.testing.assert_array_equal(simple_mesh.vertices, original_vertices)


def test_normalize_returns_new_mesh(simple_mesh: trimesh.Trimesh) -> None:
    normalized = normalize_mesh(simple_mesh)
    assert normalized is not simple_mesh

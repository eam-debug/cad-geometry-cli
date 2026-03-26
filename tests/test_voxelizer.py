from __future__ import annotations

import numpy as np
import pytest
import trimesh

from preprocessing.voxelizer import mesh_to_voxel_grid, mesh_to_point_cloud
from preprocessing.validator import normalize_mesh


def test_voxel_grid_shape(simple_mesh: trimesh.Trimesh) -> None:
    mesh = normalize_mesh(simple_mesh)
    grid = mesh_to_voxel_grid(mesh, resolution=16)
    assert grid.shape == (1, 16, 16, 16)


def test_voxel_grid_dtype(simple_mesh: trimesh.Trimesh) -> None:
    mesh = normalize_mesh(simple_mesh)
    grid = mesh_to_voxel_grid(mesh, resolution=16)
    assert grid.dtype == bool


def test_voxel_grid_has_filled_voxels(simple_mesh: trimesh.Trimesh) -> None:
    mesh = normalize_mesh(simple_mesh)
    grid = mesh_to_voxel_grid(mesh, resolution=16)
    assert grid.sum() > 0


def test_voxel_grid_different_resolutions(simple_mesh: trimesh.Trimesh) -> None:
    mesh = normalize_mesh(simple_mesh)
    grid_8 = mesh_to_voxel_grid(mesh, resolution=8)
    grid_16 = mesh_to_voxel_grid(mesh, resolution=16)
    assert grid_8.shape == (1, 8, 8, 8)
    assert grid_16.shape == (1, 16, 16, 16)
    # Higher resolution should have more filled voxels
    assert grid_16.sum() >= grid_8.sum()


def test_point_cloud_shape(simple_mesh: trimesh.Trimesh) -> None:
    pc = mesh_to_point_cloud(simple_mesh, n_points=512)
    assert pc.shape == (512, 3)


def test_point_cloud_dtype(simple_mesh: trimesh.Trimesh) -> None:
    pc = mesh_to_point_cloud(simple_mesh, n_points=128)
    assert pc.dtype == np.float32


def test_point_cloud_within_mesh_bounds(simple_mesh: trimesh.Trimesh) -> None:
    pc = mesh_to_point_cloud(simple_mesh, n_points=256)
    vmin = simple_mesh.vertices.min(axis=0)
    vmax = simple_mesh.vertices.max(axis=0)
    assert np.all(pc >= vmin - 1e-6)
    assert np.all(pc <= vmax + 1e-6)

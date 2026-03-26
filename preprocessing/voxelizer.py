from __future__ import annotations

import logging

import numpy as np
import trimesh

logger = logging.getLogger(__name__)


def mesh_to_voxel_grid(mesh: trimesh.Trimesh, resolution: int = 32) -> np.ndarray:
    """Convert a mesh to a binary voxel grid.

    The mesh should be normalized to a unit bounding box before calling
    this function. The resulting grid occupies a cube of side 1 / resolution
    pitch per voxel.

    Args:
        mesh: Input mesh (should be normalized to unit bounding box).
        resolution: Number of voxels per axis; the output grid is
            (1, resolution, resolution, resolution).

    Returns:
        Boolean numpy array of shape (1, resolution, resolution, resolution),
        channel-first for PyTorch compatibility.
    """
    pitch = 1.0 / resolution
    voxel_grid = mesh.voxelized(pitch=pitch)
    filled = voxel_grid.fill()
    matrix = filled.matrix.astype(bool)

    # Pad or crop to exactly (resolution, resolution, resolution)
    result = np.zeros((resolution, resolution, resolution), dtype=bool)
    d0 = min(matrix.shape[0], resolution)
    d1 = min(matrix.shape[1], resolution)
    d2 = min(matrix.shape[2], resolution)
    result[:d0, :d1, :d2] = matrix[:d0, :d1, :d2]

    logger.info(
        "Voxelized mesh → %dx%dx%d grid (%d filled voxels out of %d)",
        resolution,
        resolution,
        resolution,
        result.sum(),
        resolution**3,
    )
    return result[np.newaxis]  # (1, D, D, D)


def mesh_to_point_cloud(mesh: trimesh.Trimesh, n_points: int = 2048) -> np.ndarray:
    """Sample a point cloud uniformly from a mesh surface.

    Args:
        mesh: Input mesh.
        n_points: Number of points to sample.

    Returns:
        Float32 numpy array of shape (n_points, 3).
    """
    points, _ = trimesh.sample.sample_surface(mesh, n_points)
    logger.info("Sampled point cloud: %d points from mesh surface", len(points))
    return points.astype(np.float32)

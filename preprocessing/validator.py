from __future__ import annotations

import logging

import numpy as np
import trimesh

logger = logging.getLogger(__name__)


def validate_mesh(mesh: trimesh.Trimesh) -> None:
    """Validate that a mesh is suitable for inference.

    Args:
        mesh: The mesh to validate.

    Raises:
        ValueError: If the mesh is degenerate (no vertices or faces, or
            zero-volume bounding box).
    """
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Mesh is degenerate: no vertices or faces.")

    bbox_extents = mesh.bounding_box.extents
    if np.allclose(bbox_extents, 0):
        raise ValueError("Mesh bounding box has zero volume — mesh may be flat or empty.")

    if not mesh.is_watertight:
        logger.warning(
            "Mesh is not watertight (open surface). "
            "Voxelization may be inaccurate; rendering will still work."
        )


def normalize_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Center a mesh at the origin and scale it to a unit bounding box.

    Never mutates the input mesh.

    Args:
        mesh: The mesh to normalize.

    Returns:
        A new Trimesh centered at the origin with the longest axis scaled to 1.
    """
    mesh = mesh.copy()
    mesh.vertices -= mesh.centroid
    scale = mesh.bounding_box.extents.max()
    if scale > 0:
        mesh.vertices /= scale

    logger.debug(
        "Normalized mesh: centroid=%s, original scale=%.4f",
        mesh.centroid.tolist(),
        scale,
    )
    return mesh

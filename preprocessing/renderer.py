from __future__ import annotations

import io
import logging
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

import trimesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

logger = logging.getLogger(__name__)

# (elevation_deg, azimuth_deg) pairs — isometric-style coverage
_VIEW_ANGLES: list[tuple[float, float]] = [
    (35, 45),
    (35, 135),
    (35, 225),
    (35, 315),
    (0, 0),
    (0, 90),
    (0, 180),
    (0, 270),
    (90, 0),
    (-35, 45),
    (-35, 135),
    (-35, 315),
]


def render_views(
    mesh: trimesh.Trimesh,
    n_views: int = 12,
    image_size: int = 224,
    save_dir: Path | None = None,
) -> list[np.ndarray]:
    """Render multiple views of a mesh as RGB images.

    Views are distributed over azimuth/elevation angles to give broad
    spatial coverage of the geometry.

    Args:
        mesh: The mesh to render.
        n_views: Number of views to render (capped at 12).
        image_size: Output image size in pixels (square).
        save_dir: If provided, each view is saved as view_NN.png here.

    Returns:
        List of numpy arrays of shape (image_size, image_size, 3), dtype uint8.
    """
    n_views = min(n_views, len(_VIEW_ANGLES))
    images: list[np.ndarray] = []

    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    for i, (elev, azim) in enumerate(_VIEW_ANGLES[:n_views]):
        img_array = _render_single_view(mesh, elev, azim, image_size)
        images.append(img_array)

        if save_dir is not None:
            img = Image.fromarray(img_array)
            out_path = Path(save_dir) / f"view_{i:02d}_elev{int(elev)}_azim{int(azim)}.png"
            img.save(out_path)
            logger.debug("Saved render: %s", out_path)

    logger.info("Rendered %d views at %dx%d px", n_views, image_size, image_size)
    return images


def _render_single_view(
    mesh: trimesh.Trimesh,
    elevation: float,
    azimuth: float,
    image_size: int,
) -> np.ndarray:
    """Render one view of a mesh using matplotlib's 3D backend.

    Args:
        mesh: The mesh to render.
        elevation: Camera elevation angle in degrees.
        azimuth: Camera azimuth angle in degrees.
        image_size: Output image size in pixels.

    Returns:
        RGB image as a numpy array of shape (image_size, image_size, 3), uint8.
    """
    dpi = 100
    fig_size = image_size / dpi

    fig = plt.figure(figsize=(fig_size, fig_size), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_axis_off()

    verts = mesh.vertices[mesh.faces]
    collection = Poly3DCollection(
        verts,
        alpha=1.0,
        facecolor="#c8c8c8",
        edgecolor="none",
    )
    ax.add_collection3d(collection)

    vmin = mesh.vertices.min(axis=0)
    vmax = mesh.vertices.max(axis=0)
    center = (vmin + vmax) / 2.0
    half_range = (vmax - vmin).max() / 2.0 * 1.3

    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=elevation, azim=azimuth)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=dpi)
    plt.close(fig)
    buf.seek(0)

    img = Image.open(buf).convert("RGB").resize((image_size, image_size), Image.LANCZOS)
    return np.array(img, dtype=np.uint8)

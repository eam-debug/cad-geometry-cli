from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from models import get_model
from models.yolo_geometry import YOLOGeometry
from preprocessing.loader import load_mesh
from preprocessing.renderer import render_views
from preprocessing.validator import validate_mesh, normalize_mesh
from inference.formatter import build_result, InferenceResult

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_PREPROCESS = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


def run_inference(
    input_path: str | Path,
    model_name: str = "mvcnn",
    weights_path: str | Path | None = None,
    device: str = "cpu",
    n_views: int = 12,
    image_size: int = 224,
    num_classes: int = 10,
    class_labels: list[str] | None = None,
    save_renders_dir: Path | None = None,
) -> InferenceResult:
    """Run the full end-to-end CAD geometry inference pipeline.

    Steps:
        1. Load mesh from disk (.stl, .obj, or .step).
        2. Validate and normalise the mesh.
        3. Render multi-view images.
        4. Build and load the model.
        5. Run a forward pass.
        6. Return an InferenceResult with predictions and confidence scores.

    Args:
        input_path: Path to the input CAD file.
        model_name: Model name ('mvcnn', 'yolo') or path to a .pt file.
        weights_path: Optional path or URL to pretrained weights.
        device: 'cpu' or 'cuda'.
        n_views: Number of views to render (MVCNN uses all; YOLO uses only
            the first/canonical view).
        image_size: Rendered image size in pixels.
        num_classes: Number of output classes.
        class_labels: Optional list of class name strings of length
            num_classes.
        save_renders_dir: If provided, rendered views are saved here as PNG.

    Returns:
        An InferenceResult with the predicted class and confidence scores.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: If the mesh is degenerate or the model name is unknown.
        RuntimeError: If STEP loading fails due to missing pythonocc-core.
    """
    torch_device = _resolve_device(device)

    # --- Preprocessing ---
    logger.info("Loading mesh: %s", input_path)
    mesh = load_mesh(input_path)
    validate_mesh(mesh)
    mesh = normalize_mesh(mesh)

    logger.info("Rendering %d view(s) at %dx%d", n_views, image_size, image_size)
    raw_views = render_views(mesh, n_views=n_views, image_size=image_size,
                             save_dir=save_renders_dir)

    # --- Model ---
    logger.info("Building model '%s' with %d classes", model_name, num_classes)
    model = get_model(model_name, num_classes=num_classes,
                      pretrained_weights=weights_path)
    model.to(torch_device)
    model.eval()

    # --- Prepare input tensor ---
    pil_views = [Image.fromarray(v) for v in raw_views]
    tensors = [_PREPROCESS(img) for img in pil_views]  # each: (3, 224, 224)
    views_tensor = torch.stack(tensors, dim=0).to(torch_device)  # (N, 3, 224, 224)

    if isinstance(model, YOLOGeometry):
        # YOLO takes the canonical isometric view only
        views_tensor = views_tensor[0:1]  # (1, 3, H, W)

    # --- Inference ---
    logger.info("Running inference on device: %s", torch_device)
    with torch.no_grad():
        logits = model(views_tensor)  # (1, num_classes)

    result = build_result(
        logits=logits,
        model_name=model_name,
        input_path=str(input_path),
        class_labels=class_labels,
    )
    logger.info(
        "Predicted '%s' with confidence %.1f%%",
        result.predicted_class,
        result.confidence * 100,
    )
    return result


def _resolve_device(device: str) -> torch.device:
    """Return a torch.device, falling back to CPU if CUDA is unavailable.

    Args:
        device: 'cpu' or 'cuda'.

    Returns:
        A torch.device instance.
    """
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available — falling back to CPU.")
        return torch.device("cpu")
    return torch.device(device)

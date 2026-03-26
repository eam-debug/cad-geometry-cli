from __future__ import annotations

from pathlib import Path

import torch

from models.base import BaseGeometryModel
from models.mvcnn import MVCNN
from models.yolo_geometry import YOLOGeometry

_REGISTRY: dict[str, type[BaseGeometryModel]] = {
    "mvcnn": MVCNN,
    "yolo": YOLOGeometry,
}


def get_model(
    name: str,
    num_classes: int = 10,
    pretrained_weights: str | Path | None = None,
    **kwargs: object,
) -> BaseGeometryModel:
    """Build and return a geometry model by name or file path.

    Args:
        name: Registered model name ('mvcnn' or 'yolo') or a path to a
            .pt/.pth file containing a serialised BaseGeometryModel.
        num_classes: Number of output classes.
        pretrained_weights: Optional path or URL to a weight file (.pt/.pth)
            whose state dict is loaded into the model after construction.
        **kwargs: Extra keyword arguments forwarded to the model constructor.

    Returns:
        An instantiated, weight-loaded BaseGeometryModel in eval mode.

    Raises:
        ValueError: If name is not a known model and not a valid .pt file path.
    """
    if name in _REGISTRY:
        model = _REGISTRY[name](num_classes=num_classes, **kwargs)
    else:
        file_path = Path(name)
        if file_path.exists() and file_path.suffix in {".pt", ".pth"}:
            model = torch.load(file_path, map_location="cpu", weights_only=False)
            if not isinstance(model, BaseGeometryModel):
                raise ValueError(
                    f"Object loaded from {file_path} is not a BaseGeometryModel. "
                    f"Got: {type(model).__name__}"
                )
        else:
            raise ValueError(
                f"Unknown model '{name}'. Registered models: {sorted(_REGISTRY)}. "
                "Or provide a path to a .pt/.pth file."
            )

    if pretrained_weights is not None:
        model.load_weights(pretrained_weights)

    return model


__all__ = ["BaseGeometryModel", "MVCNN", "YOLOGeometry", "get_model"]

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import torch
import torch.nn as nn


class BaseGeometryModel(nn.Module, ABC):
    """Abstract base class for all geometry classification models.

    Subclasses must implement :meth:`forward`. They optionally override
    :attr:`num_classes` to expose the output class count.
    """

    num_classes: int

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass.

        Args:
            x: Input tensor. Shape is model-specific.

        Returns:
            Logits of shape (batch_size, num_classes).
        """

    def load_weights(self, path: str | Path) -> None:
        """Load a state dict from a local file or HTTPS URL.

        Supports weight files that are either plain state dicts or
        checkpoints with a 'state_dict' key (e.g. from PyTorch Lightning).

        Args:
            path: Local path or HTTPS URL to a .pt or .pth weights file.

        Raises:
            FileNotFoundError: If a local path does not exist.
            RuntimeError: If the state dict is incompatible with this model.
        """
        path_str = str(path)
        if path_str.startswith("https://") or path_str.startswith("http://"):
            state_dict = torch.hub.load_state_dict_from_url(
                path_str, map_location="cpu", weights_only=True
            )
        else:
            local = Path(path_str)
            if not local.exists():
                raise FileNotFoundError(f"Weights file not found: {local}")
            state_dict = torch.load(local, map_location="cpu", weights_only=True)

        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if missing:
            import logging
            logging.getLogger(__name__).warning(
                "Missing keys when loading weights: %s", missing
            )
        if unexpected:
            import logging
            logging.getLogger(__name__).warning(
                "Unexpected keys when loading weights: %s", unexpected
            )

    @property
    def device(self) -> torch.device:
        """Return the device that model parameters reside on."""
        return next(self.parameters()).device

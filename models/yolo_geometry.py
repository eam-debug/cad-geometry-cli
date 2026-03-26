from __future__ import annotations

import torch
import torch.nn as nn

from models.base import BaseGeometryModel


class _ConvBlock(nn.Module):
    """Conv → BatchNorm → LeakyReLU building block (Darknet-style)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class YOLOGeometry(BaseGeometryModel):
    """YOLO-inspired single-view CNN for 3D geometry classification.

    Uses a lightweight Darknet-style backbone (alternating 3x3 and 1x1
    convolution blocks with strided downsampling) followed by global
    average pooling and a two-layer classification head.

    Takes the canonical isometric view of a mesh (index 0 from the
    renderer) as its sole input.

    Input tensor shape: (1, 3, H, W).
    """

    def __init__(self, num_classes: int = 10) -> None:
        """Initialise YOLOGeometry.

        Args:
            num_classes: Number of output classes.
        """
        super().__init__()
        self.num_classes = num_classes

        self.backbone = nn.Sequential(
            _ConvBlock(3, 32, 3, stride=1),
            _ConvBlock(32, 64, 3, stride=2),
            _ConvBlock(64, 128, 3, stride=1),
            _ConvBlock(128, 64, 1, stride=1),
            _ConvBlock(64, 128, 3, stride=2),
            _ConvBlock(128, 256, 3, stride=1),
            _ConvBlock(256, 128, 1, stride=1),
            _ConvBlock(128, 256, 3, stride=2),
            _ConvBlock(256, 512, 3, stride=1),
            _ConvBlock(512, 256, 1, stride=1),
            _ConvBlock(256, 512, 3, stride=2),
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on a single rendered view.

        Args:
            x: Float tensor of shape (1, 3, H, W).

        Returns:
            Logits of shape (1, num_classes).
        """
        features = self.backbone(x)        # (1, 512, h, w)
        pooled = self.global_pool(features)  # (1, 512, 1, 1)
        return self.classifier(pooled)     # (1, num_classes)

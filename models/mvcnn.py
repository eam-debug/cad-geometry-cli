from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models

from models.base import BaseGeometryModel


class MVCNN(BaseGeometryModel):
    """Multi-View CNN for 3D geometry classification.

    Each of the N rendered views is encoded independently by a shared
    ResNet-18 backbone, then per-view feature vectors are aggregated via
    element-wise max pooling before a two-layer classification head.

    Reference:
        Su et al., "Multi-View Convolutional Neural Networks for 3D Shape
        Recognition", ICCV 2015.

    Input tensor shape: (N, 3, H, W) where N is the number of views for
    a single CAD model. The model is designed for single-sample inference
    (one mesh at a time); batch across meshes is handled in the pipeline.
    """

    def __init__(self, num_classes: int = 10) -> None:
        """Initialise MVCNN.

        Args:
            num_classes: Number of output classes.
        """
        super().__init__()
        self.num_classes = num_classes

        backbone = tv_models.resnet18(weights=None)
        feature_dim: int = backbone.fc.in_features
        backbone.fc = nn.Identity()  # remove original classifier
        self.backbone = backbone

        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass over N views of one mesh.

        Args:
            x: Float tensor of shape (N, 3, H, W) — N rendered views,
               each of height H and width W.

        Returns:
            Logits of shape (1, num_classes).
        """
        # x: (N, 3, H, W)
        features = self.backbone(x)          # (N, feature_dim)
        pooled, _ = features.max(dim=0, keepdim=True)  # (1, feature_dim)
        return self.classifier(pooled)       # (1, num_classes)

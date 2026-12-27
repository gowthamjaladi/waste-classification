"""Hybrid CNN models for waste classification.

Both models run the same image through two ImageNet backbones, join the two
pooled feature vectors and classify the result with a small MLP head:

    image --> DenseNet ----> features (2208 or 1920) --+
          |                                            +--> concat --> FC 512 --> ReLU --> Dropout 0.3 --> FC n --> LogSoftmax
          +-> MobileNetV2 -> features (1280) ----------+

* SWS-Net (proposed): DenseNet161 + MobileNetV2, 11 classes.
* RWC-Net (baseline): DenseNet201 + MobileNetV2, 9 classes.

The attribute names (``densenet``, ``mobilenet``, ``fc``) match the original
training code, so the saved ``.pth`` state dicts load without renaming.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models

from config import RWCNET_CLASSES, SWSNET_CLASSES

DENSENET_FEATURES = {"densenet161": 2208, "densenet201": 1920}
MOBILENET_FEATURES = 1280


class HybridWasteNet(nn.Module):
    """DenseNet + MobileNetV2 feature-fusion classifier."""

    def __init__(self, num_classes: int, densenet: str = "densenet161",
                 pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        if densenet not in DENSENET_FEATURES:
            raise ValueError(f"densenet must be one of {list(DENSENET_FEATURES)}")

        dn_weights = "IMAGENET1K_V1" if pretrained else None
        mb_weights = "IMAGENET1K_V1" if pretrained else None
        self.densenet = getattr(models, densenet)(weights=dn_weights)
        self.mobilenet = models.mobilenet_v2(weights=mb_weights)

        # Drop the ImageNet classifiers; keep the pooled feature vectors.
        self.densenet.classifier = nn.Identity()
        self.mobilenet.classifier = nn.Identity()

        in_features = DENSENET_FEATURES[densenet] + MOBILENET_FEATURES
        self.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
            nn.LogSoftmax(dim=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.densenet(x)
        x2 = self.mobilenet(x)
        return self.fc(torch.cat((x1, x2), dim=1))


class SWSNet(HybridWasteNet):
    """Proposed model: DenseNet161 + MobileNetV2 (11 classes)."""

    def __init__(self, num_classes: int = len(SWSNET_CLASSES), pretrained: bool = False):
        super().__init__(num_classes, densenet="densenet161", pretrained=pretrained)


class RWCNet(HybridWasteNet):
    """Baseline model: DenseNet201 + MobileNetV2 (9 classes)."""

    def __init__(self, num_classes: int = len(RWCNET_CLASSES), pretrained: bool = False):
        super().__init__(num_classes, densenet="densenet201", pretrained=pretrained)


def describe_state_dict(state_dict: dict) -> tuple[str, int]:
    """Work out (densenet variant, number of classes) from saved weights."""
    norm5 = state_dict["densenet.features.norm5.weight"]
    num_features = norm5.shape[0]
    variants = {v: k for k, v in DENSENET_FEATURES.items()}
    if num_features not in variants:
        raise ValueError(f"Unrecognised DenseNet with {num_features} output features")
    num_classes = state_dict["fc.3.weight"].shape[0]
    return variants[num_features], num_classes


def load_model(weights_path: str, device: str | torch.device = "cpu",
               classes: list[str] | None = None) -> tuple[HybridWasteNet, list[str], str]:
    """Load any checkpoint produced by this project.

    The architecture and class list are worked out from the weights, so the
    same code serves SWS-Net and RWC-Net checkpoints.

    Returns ``(model, class_names, model_name)``.
    """
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    densenet, num_classes = describe_state_dict(state_dict)

    if classes is None:
        if num_classes == len(SWSNET_CLASSES):
            classes = SWSNET_CLASSES
        elif num_classes == len(RWCNET_CLASSES):
            classes = RWCNET_CLASSES
        else:
            raise ValueError(
                f"Checkpoint has {num_classes} classes; pass the class list explicitly")
    if len(classes) != num_classes:
        raise ValueError(f"Got {len(classes)} class names for a {num_classes}-class model")

    model = HybridWasteNet(num_classes, densenet=densenet)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    name = "SWS-Net" if densenet == "densenet161" else "RWC-Net"
    return model, list(classes), name

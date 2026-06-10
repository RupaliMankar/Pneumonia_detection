"""
Two architectures selectable from config:
  - SimpleCNN   : 4-layer CNN
  - ResNet18    : pretrained torchvision ResNet18 (fine-tuned head)

Usage:
    from src.model import get_model
    model = get_model()
"""

import torch.nn as nn
from torchvision import models

from src.config_loader import cfg


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        d = cfg.model.dropout
        self.features = nn.Sequential(
            nn.Conv2d(3, 32,  3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128,3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128,256,3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 14 * 14, 256), nn.ReLU(),
            nn.Dropout(d),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_resnet18():
    """
    Fine-tuning strategy:
        1. Load ImageNet pretrained weights.
        2. Replace final FC layer with a binary output (1 logit).
        3. Freeze all layers except the new head — fast first-pass training.
        4. (Optional) Unfreeze all for a second lower-LR fine-tune pass.
    """
    weights = models.ResNet18_Weights.DEFAULT if cfg.model.pretrained else None
    m = models.resnet18(weights=weights)

    # Freeze backbone
    for p in m.parameters():
        p.requires_grad = False

    # Replace head (in_features=512 for resnet18)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def get_model() -> nn.Module:
    arch = cfg.model.architecture
    if arch == "SimpleCNN":
        return SimpleCNN()
    elif arch == "ResNet18":
        return get_resnet18()
    else:
        raise ValueError(f"Unknown architecture: {arch}. Use 'SimpleCNN' or 'ResNet18'.")
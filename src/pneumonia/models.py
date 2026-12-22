"""Model definitions: SimpleCNN plus pretrained ResNet18, EfficientNet-B0 and ViT-B/16."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import torch.nn as nn
from torchvision import models

log = logging.getLogger(__name__)


class SimpleCNN(nn.Module):
    """4 conv blocks + batch norm + dropout, trained from scratch."""

    def __init__(self, dropout: float = 0.5):
        super().__init__()

        def block(c_in, c_out):
            return [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                    nn.ReLU(), nn.MaxPool2d(2)]

        self.features = nn.Sequential(*block(3, 32), *block(32, 64),
                                      *block(64, 128), *block(128, 256))
        # Adaptive pooling: works for any image size
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


# Every model ends in ONE logit: sigmoid(logit) = P(pneumonia).
def get_resnet18(pretrained: bool = True, dropout: float = 0.5, **_):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, 1))
    return m


def get_efficientnet_b0(pretrained: bool = True, dropout: float = 0.5, **_):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    m = models.efficientnet_b0(weights=weights)
    m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, 1))
    return m


def get_vit_b16(pretrained: bool = True, dropout: float = 0.5, img_size: int = 224, **_):
    # torchvision's ViT is built for 224x224 inputs only (14x14 patches of 16 px)
    if img_size != 224:
        raise ValueError("ViT_B16 needs data.img_size = 224")
    weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
    m = models.vit_b_16(weights=weights)
    m.heads = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.hidden_dim, 1))
    return m


# arch → builder, head modules, last-block modules (stage-2 fine-tuning), GradCAM target layer
REGISTRY = {
    "ResNet18": dict(build=get_resnet18,
                     head=lambda m: [m.fc],
                     last=lambda m: [m.layer4],
                     cam=lambda m: [m.layer4[-1]]),
    "EfficientNetB0": dict(build=get_efficientnet_b0,
                           head=lambda m: [m.classifier],
                           last=lambda m: [m.features[-3:]],                       # last 3 stages
                           cam=lambda m: [m.features[-1]]),
    "ViT_B16": dict(build=get_vit_b16,
                    head=lambda m: [m.heads],
                    last=lambda m: [m.encoder.layers[-2:], m.encoder.ln],          # last 2 blocks
                    cam=lambda m: [m.encoder.layers[-1].ln_1]),
}
ARCHITECTURES = ["SimpleCNN", *REGISTRY]


def get_model(arch: str, pretrained: bool = True, dropout: float = 0.5, img_size: int = 224) -> nn.Module:
    if arch == "SimpleCNN":
        return SimpleCNN(dropout=dropout)
    if arch in REGISTRY:
        return REGISTRY[arch]["build"](pretrained=pretrained, dropout=dropout, img_size=img_size)
    raise ValueError(f"Unknown architecture {arch!r}. Choose from: {', '.join(ARCHITECTURES)}")


def set_trainable(model: nn.Module, stage: str, arch: str, unfreeze: str = "last_block") -> None:
    """
    stage 'head'     → only the new classifier head learns
    stage 'finetune' → head + the last block(s) (or everything if unfreeze == "all")
    SimpleCNN has no pretrained backbone, so everything is always trainable.
    """
    if arch not in REGISTRY:
        for p in model.parameters():
            p.requires_grad = True
        return

    for p in model.parameters():
        p.requires_grad = False
    for mod in REGISTRY[arch]["head"](model):
        for p in mod.parameters():
            p.requires_grad = True

    if stage == "finetune":
        parts = [model] if unfreeze == "all" else REGISTRY[arch]["last"](model)
        for mod in parts:
            for p in mod.parameters():
                p.requires_grad = True

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    log.info("[%s / %s] trainable parameters: %s of %s", arch, stage, f"{n_train:,}", f"{n_total:,}")


def keep_frozen_bn_eval(model: nn.Module) -> None:
    """Frozen BatchNorm layers must not keep updating their running statistics."""
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            params = list(mod.parameters())
            if params and not any(p.requires_grad for p in params):
                mod.eval()


def get_finetune_lr(cfg: SimpleNamespace, arch: str) -> float:
    return getattr(cfg.training.finetune_lr_overrides, arch, cfg.training.finetune_lr)

"""GradCAM: shows WHERE in the X-ray the model looks.

A model can reach a high score by reading corner text or equipment markers, so
always look at these heatmaps before trusting a model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import IMAGENET_MEAN, IMAGENET_STD
from .models import REGISTRY


def get_target_layer(model, arch: str):
    """The layer whose activations GradCAM explains."""
    if arch == "SimpleCNN":
        return [model.features[-2]]    # ReLU right after the last Conv2d/BatchNorm
    if arch in REGISTRY:
        return REGISTRY[arch]["cam"](model)
    raise ValueError(f"GradCAM not configured for {arch}")


def vit_reshape_transform(tensor, h: int = 14, w: int = 14):
    """ViT gives (batch, 1 + 14*14 tokens, channels); GradCAM needs (batch, channels, 14, 14)."""
    grid = tensor[:, 1:, :].reshape(tensor.size(0), h, w, tensor.size(2))   # drop the class token
    return grid.permute(0, 3, 1, 2)


def denormalise(tensor) -> np.ndarray:
    """ImageNet-normalised CHW tensor → [0,1] HWC float32 array for display."""
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    return np.clip(np.array(IMAGENET_STD) * img + np.array(IMAGENET_MEAN), 0, 1).astype(np.float32)


def gradcam_heatmap(model, arch: str, x: torch.Tensor) -> np.ndarray:
    """Heatmap (H, W) in [0, 1] for P(pneumonia). `x` is a (1, 3, H, W) normalised tensor."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

    model.eval()
    # GradCAM needs gradients. If layers were frozen (requires_grad=False) they would
    # produce none, and GradCAM fails with "'NoneType' object has no attribute 'shape'".
    for p in model.parameters():
        p.requires_grad_(True)

    reshape = vit_reshape_transform if arch == "ViT_B16" else None
    with torch.enable_grad(), GradCAM(model=model, target_layers=get_target_layer(model, arch),
                                      reshape_transform=reshape) as cam:
        return cam(input_tensor=x, targets=[BinaryClassifierOutputTarget(1)])[0]


def overlay_heatmap(rgb_01: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """Blend the heatmap onto an RGB float image in [0,1]. Returns uint8 RGB."""
    from pytorch_grad_cam.utils.image import show_cam_on_image
    return show_cam_on_image(rgb_01.astype(np.float32), heatmap, use_rgb=True)


def explain_images(model, arch: str, dataset, indices, device, threshold: float) -> list:
    """GradCAM rows (rgb, overlay, prob, predicted label, true label) for the chosen dataset items."""
    rows = []
    for i in indices:
        img, label = dataset[i]
        x = img.unsqueeze(0).to(device)
        heat = gradcam_heatmap(model, arch, x)
        rgb = denormalise(img)
        with torch.no_grad():
            prob = float(torch.sigmoid(model(x)).item())
        rows.append((rgb, overlay_heatmap(rgb, heat), prob,
                     "Pneumonia" if prob >= threshold else "Normal",
                     "Pneumonia" if int(label) == 1 else "Normal"))
    return rows


def mixed_test_indices(test_dataset, per_class: int = 3) -> list[int]:
    """The test folder is sorted NORMAL first, so take a few images of each class."""
    targets = list(test_dataset.targets)
    normal = [i for i, t in enumerate(targets) if t == 0][:per_class]
    pneumonia = [i for i, t in enumerate(targets) if t == 1][:per_class]
    return normal + pneumonia


def save_gradcam_grid(model, arch: str, test_dataset, device, threshold: float, out_path: Path,
                      per_class: int = 3) -> None:
    from .plots import plot_gradcam_grid
    rows = explain_images(model, arch, test_dataset, mixed_test_indices(test_dataset, per_class),
                          device, threshold)
    plot_gradcam_grid(rows, arch, out_path)

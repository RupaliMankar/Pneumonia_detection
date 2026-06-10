"""
DataLoader factory. All magic numbers come from cfg.
Key design decisions documented inline.
"""

import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from src.config_loader import cfg


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((cfg.data.img_size, cfg.data.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((cfg.data.img_size, cfg.data.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def get_dataloaders(base_dir, weighted_sampling="false"):
    """
    Why re-split training data:
        Original Kaggle val set has ~16 images — too small for reliable metrics.
        We carve 20% from training (stratified) for a proper validation set.

    Why WeightedRandomSampler:
        Pneumonia:Normal ~3:1. Sampler oversamples minority class per mini-batch.

    pos_weight is computed DYNAMICALLY from the actual split (was hardcoded before).

    Returns:
        train_loader, val_loader, test_loader, class_names, pos_weight (float)
    """
    base_dir = cfg.data.base_dir
    train_tf, val_tf = get_transforms()

    full_dataset = datasets.ImageFolder(f"{base_dir}/train", transform=train_tf)
    targets = np.array(full_dataset.targets)

    train_idx, val_idx = train_test_split(
        np.arange(len(targets)),
        test_size=cfg.data.val_split,
        stratify=targets,
        random_state=cfg.data.random_seed,
    )

    train_ds = Subset(full_dataset, train_idx)
    val_ds   = Subset(
        datasets.ImageFolder(f"{base_dir}/train", transform=val_tf),
        val_idx,
    )

    # ── Compute pos_weight from actual counts ────────────────────────────
    train_targets  = targets[train_idx]
    class_counts   = np.bincount(train_targets)      # [n_normal, n_pneumonia]
    pos_weight     = float(class_counts[0]) / float(class_counts[1])
    print(f"Class counts  — Normal: {class_counts[0]}, Pneumonia: {class_counts[1]}")
    print(f"pos_weight    — {pos_weight:.4f}")

    # ── Weighted sampler ─────────────────────────────────────────────────
    if cfg.training.weighted_sampling:
        class_weights  = 1.0 / class_counts
        sample_weights = [class_weights[t] for t in train_targets]
        sampler = WeightedRandomSampler(
            sample_weights, len(sample_weights), replacement=True
        )
        train_loader = DataLoader(
            train_ds, batch_size=cfg.data.batch_size,
            sampler=sampler, num_workers=cfg.data.num_workers,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=cfg.data.batch_size,
            shuffle=True, num_workers=cfg.data.num_workers,
        )

    val_loader = DataLoader(
        val_ds, batch_size=cfg.data.batch_size,
        shuffle=False, num_workers=cfg.data.num_workers,
    )
    test_ds = datasets.ImageFolder(f"{base_dir}/test", transform=val_tf)
    test_loader = DataLoader(
        test_ds, batch_size=cfg.data.batch_size,
        shuffle=False, num_workers=cfg.data.num_workers,
    )

    return train_loader, val_loader, test_loader, full_dataset.classes, pos_weight
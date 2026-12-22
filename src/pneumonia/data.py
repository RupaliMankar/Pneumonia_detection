"""Datasets, transforms and data loaders."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

from .utils import patient_id

log = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def eval_transform(img_size: int = 224) -> transforms.Compose:
    """Resize + normalise only. Used for validation, test AND the API (must stay identical)."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(cfg: SimpleNamespace) -> transforms.Compose:
    a = cfg.augmentation
    aug = []
    if a.horizontal_flip:
        aug.append(transforms.RandomHorizontalFlip())
    aug += [
        transforms.RandomAffine(degrees=a.rotation_deg,
                                translate=(a.translate, a.translate),
                                scale=(a.scale_min, a.scale_max)),
        transforms.ColorJitter(brightness=a.brightness, contrast=a.contrast),
    ]
    size = cfg.data.img_size
    return transforms.Compose([
        transforms.Resize((size, size)), *aug,
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def split_train_val(full_dataset: datasets.ImageFolder, cfg: SimpleNamespace):
    """
    Stratified split of the Kaggle 'train' folder into train/val.
    With patient_level_split, all X-rays of a patient go to the same side, so the
    validation score is not inflated by near-duplicate images.
    """
    seed = cfg.data.random_seed
    targets = np.array(full_dataset.targets)
    idx = np.arange(len(targets))

    if cfg.data.patient_level_split:
        groups = np.array([patient_id(p) for p, _ in full_dataset.samples])
        n_splits = max(2, round(1 / cfg.data.val_split))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, val_idx = next(sgkf.split(idx, targets, groups))
        shared = set(groups[train_idx]) & set(groups[val_idx])
        log.info("Patient-level split | patients shared by train and val: %d", len(shared))
    else:
        train_idx, val_idx = train_test_split(idx, test_size=cfg.data.val_split,
                                              stratify=targets, random_state=seed)
    return train_idx, val_idx


@dataclass
class Loaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    class_names: list[str]
    pos_weight: float


def get_dataloaders(cfg: SimpleNamespace) -> Loaders:
    """
    1. Kaggle's own val folder has only 16 images - too small to trust. It is NOT used;
       ~20% of the training folder becomes the validation set instead.
    2. Pneumonia:Normal is ~3:1. EITHER the sampler OR pos_weight corrects this, not both.
    """
    base_dir = cfg.data.base_dir
    seed = cfg.data.random_seed
    weighted_sampling = cfg.training.weighted_sampling
    loader_kw = dict(batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
                     pin_memory=torch.cuda.is_available())

    # Two ImageFolder objects over the same folder: one with augmentation, one without
    full_train = datasets.ImageFolder(os.path.join(base_dir, "train"), transform=train_transform(cfg))
    full_val = datasets.ImageFolder(os.path.join(base_dir, "train"), transform=eval_transform(cfg.data.img_size))
    targets = np.array(full_train.targets)

    train_idx, val_idx = split_train_val(full_train, cfg)
    train_ds, val_ds = Subset(full_train, train_idx), Subset(full_val, val_idx)

    train_targets = targets[train_idx]
    class_counts = np.bincount(train_targets)
    log.info("Class distribution train: %s | val: %s", class_counts, np.bincount(targets[val_idx]))

    # pos_weight = n_negative / n_positive, used only when the sampler is OFF
    pos_weight = 1.0
    if cfg.training.use_pos_weight:
        if weighted_sampling:
            log.warning("use_pos_weight ignored: weighted_sampling already balances the batches.")
        else:
            pos_weight = float(class_counts[0]) / float(class_counts[1])
    log.info("pos_weight: %.4f", pos_weight)

    g = torch.Generator().manual_seed(seed)
    if weighted_sampling:
        sample_weights = torch.as_tensor((1.0 / class_counts)[train_targets], dtype=torch.double)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights),
                                        replacement=True, generator=g)
        train_loader = DataLoader(train_ds, sampler=sampler, **loader_kw)
    else:
        train_loader = DataLoader(train_ds, shuffle=True, generator=g, **loader_kw)

    # Validation and test are only scored, never learned from: no shuffling needed
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    test_ds = datasets.ImageFolder(os.path.join(base_dir, "test"), transform=eval_transform(cfg.data.img_size))
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kw)

    return Loaders(train_loader, val_loader, test_loader, full_train.classes, pos_weight)

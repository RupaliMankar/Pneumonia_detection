"""Training loop (two stages: head first, then fine-tune the last block)."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from .data import Loaders
from .models import REGISTRY, get_finetune_lr, keep_frozen_bn_eval, set_trainable

log = logging.getLogger(__name__)

HISTORY_KEYS = ["train_loss", "val_loss", "val_auc", "val_acc",
                "val_precision", "val_recall", "val_f1"]


def get_scheduler(optimizer, cfg: SimpleNamespace, epochs: int):
    name = cfg.training.scheduler
    if name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min",
            patience=cfg.training.plateau_patience,
            factor=cfg.training.plateau_factor)
    return None  # "none"


@torch.no_grad()
def predict(model, loader, device, criterion=None):
    """Returns (probabilities, labels, mean loss or None)."""
    model.eval()
    all_probs, all_labels, total_loss = [], [], 0.0
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        if criterion is not None:
            total_loss += criterion(logits, labels.float().unsqueeze(1).to(device)).item()
        all_probs.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())   # squeeze(1): safe for batch size 1
        all_labels.append(labels.numpy())
    mean_loss = total_loss / len(loader) if criterion is not None else None
    return np.concatenate(all_probs), np.concatenate(all_labels), mean_loss


def train_model(model, loaders: Loaders, cfg: SimpleNamespace, device, epochs: int, lr: float,
                weights_path: Path, history: dict | None = None, best_auc: float = -1.0,
                stage: str = "head"):
    """
    One training stage. The best model across ALL stages is saved by validation AUC,
    which (unlike F1 at 0.5) does not depend on a threshold.
    """
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([loaders.pos_weight], device=device))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(params, lr=lr)
    scheduler = get_scheduler(optimizer, cfg, epochs)
    thresh = cfg.evaluation.default_threshold

    history = history if history is not None else {k: [] for k in HISTORY_KEYS}

    for epoch in range(epochs):
        model.train()
        keep_frozen_bn_eval(model)
        train_loss = 0.0
        for images, labels in loaders.train:
            images = images.to(device, non_blocking=True)
            labels = labels.float().unsqueeze(1).to(device)

            loss = criterion(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(loaders.train)

        # ── validation ───────────────────────────────────────────────────────
        probs, labels_np, val_loss = predict(model, loaders.val, device, criterion)
        preds = (probs >= thresh).astype(int)
        val_auc = roc_auc_score(labels_np, probs)

        values = dict(train_loss=train_loss, val_loss=val_loss, val_auc=val_auc,
                      val_acc=accuracy_score(labels_np, preds),
                      val_precision=precision_score(labels_np, preds, zero_division=0),
                      val_recall=recall_score(labels_np, preds, zero_division=0),
                      val_f1=f1_score(labels_np, preds, zero_division=0))
        for k, v in values.items():
            history[k].append(v)

        log.info("[%s] epoch %d/%d | train loss %.4f | val loss %.4f | val AUC %.4f | "
                 "recall@%s %.4f | F1@%s %.4f", stage, epoch + 1, epochs, train_loss, val_loss,
                 val_auc, thresh, values["val_recall"], thresh, values["val_f1"])

        if scheduler is not None:
            scheduler.step(val_loss) if cfg.training.scheduler == "plateau" else scheduler.step()

        if val_auc > best_auc:
            best_auc = val_auc
            Path(weights_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), weights_path)
            log.info("   best val AUC %.4f - weights saved", best_auc)

    return history, best_auc


def fit(model, arch: str, loaders: Loaders, cfg: SimpleNamespace, device, weights_path: Path):
    """Stage 1 (head) then, for pretrained models, stage 2 (fine-tune the last block)."""
    set_trainable(model, "head", arch, cfg.training.unfreeze)
    history, best_auc = train_model(model, loaders, cfg, device, cfg.training.epochs,
                                    cfg.training.learning_rate, weights_path, stage="head")

    finetuned = arch in REGISTRY and cfg.training.finetune_epochs > 0
    if finetuned:
        set_trainable(model, "finetune", arch, cfg.training.unfreeze)
        history, best_auc = train_model(model, loaders, cfg, device, cfg.training.finetune_epochs,
                                        get_finetune_lr(cfg, arch), weights_path,
                                        history=history, best_auc=best_auc, stage="finetune")
    return history, best_auc, finetuned

"""
Training loop with:
  - Dynamic pos_weight (no more hardcoded 1073/3099)
  - LR scheduler (cosine or plateau, from config)
  - Best model saved by F1 (better than accuracy for imbalanced medical data)
  - Loss and F1 curves saved to outputs/plots/
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config_loader import cfg


def get_scheduler(optimizer):
    s = cfg.training.scheduler
    if s == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.training.cosine_t_max
        )
    elif s == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            patience=cfg.training.plateau_patience,
            factor=cfg.training.plateau_factor,
        )
    return None


def train_model(model, train_loader, val_loader, device, pos_weight: float):
    """
    Args:
        pos_weight: computed dynamically in dataset.py — no magic constants.
    """
    os.makedirs(cfg.output.models_dir, exist_ok=True)
    os.makedirs(cfg.output.plots_dir,  exist_ok=True)
    model_path = os.path.join(cfg.output.models_dir, cfg.output.best_model_name)

    pw = torch.tensor([pos_weight]).to(device) if cfg.training.use_pos_weight else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
    scheduler = get_scheduler(optimizer)

    best_f1 = 0.0
    thresh  = cfg.evaluation.default_threshold
    history = {k: [] for k in
               ["train_loss", "val_loss", "val_acc", "val_prec", "val_rec", "val_f1"]}

    for epoch in range(cfg.training.epochs):
        # ── TRAIN ────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # ── VALIDATE ─────────────────────────────────────────────────────
        model.eval()
        val_loss, all_preds, all_labels = 0.0, [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                probs = torch.sigmoid(outputs)
                preds = (probs > thresh).cpu().numpy()
                all_preds.extend(preds.flatten())
                all_labels.extend(labels.cpu().numpy().flatten())

        # ── METRICS ──────────────────────────────────────────────────────
        acc  = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, zero_division=0)
        rec  = recall_score(all_labels, all_preds,    zero_division=0)
        f1   = f1_score(all_labels, all_preds,        zero_division=0)

        history["train_loss"].append(train_loss / len(train_loader))
        history["val_loss"].append(val_loss / len(val_loader))
        history["val_acc"].append(acc)
        history["val_prec"].append(prec)
        history["val_rec"].append(rec)
        history["val_f1"].append(f1)

        print(f"Epoch {epoch+1}/{cfg.training.epochs} | "
              f"Loss: {train_loss:.4f} | Acc: {acc:.4f} | "
              f"Rec: {rec:.4f} | F1: {f1:.4f}")

        # ── LR SCHEDULER ─────────────────────────────────────────────────
        if scheduler:
            if cfg.training.scheduler == "plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # ── SAVE BEST ────────────────────────────────────────────────────
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), model_path)
            print(f"  Best F1 {best_f1:.4f} — model saved.")

    _save_curves(history)
    print(f"Training complete. Best val F1: {best_f1:.4f}")
    return history


def _save_curves(history):
    plots = cfg.output.plots_dir

    plt.figure()
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"],   label="Val Loss")
    plt.legend(); plt.title("Loss curves")
    plt.savefig(os.path.join(plots, "loss_curve.png")); plt.close()

    plt.figure()
    plt.plot(history["val_f1"],  label="F1")
    plt.plot(history["val_rec"], label="Recall")
    plt.plot(history["val_prec"],label="Precision")
    plt.legend(); plt.title("Validation metrics")
    plt.savefig(os.path.join(plots, "val_metrics.png")); plt.close()
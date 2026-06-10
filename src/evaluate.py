"""
Evaluation with THRESHOLD SWEEP over the ROC curve.

Three sweep strategies (set in config.yaml → evaluation.sweep_metric):
  - "youden"          : maximises Sensitivity + Specificity − 1
                        (standard medical imaging choice)
  - "f1"              : maximises F1 score
  - "recall_priority" : smallest threshold where recall >= cfg.evaluation.min_recall
                        (use when missing pneumonia is the worst outcome)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_curve, auc, confusion_matrix,
)

from src.config_loader import cfg


# ── Collect raw probabilities ─────────────────────────────────────────────────

def collect_probs(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images  = images.to(device)
            outputs = model(images)
            probs   = torch.sigmoid(outputs).squeeze().cpu().numpy()
            all_probs.extend(np.atleast_1d(probs))
            all_labels.extend(labels.numpy())
    return np.array(all_probs), np.array(all_labels)


# ── Threshold sweep ───────────────────────────────────────────────────────────

def find_optimal_threshold(probs, labels):
    """
    Sweep thresholds from 0.01 to 0.99 and pick the best one
    according to cfg.evaluation.sweep_metric.

    Returns:
        best_threshold (float), sweep_df (DataFrame with all results)
    """
    thresholds   = np.linspace(0.01, 0.99, 199)
    fpr, tpr, _  = roc_curve(labels, probs)
    roc_auc      = auc(fpr, tpr)

    rows = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        rows.append({
            "threshold": round(float(t), 4),
            "f1":        f1_score(labels, preds,        zero_division=0),
            "precision": precision_score(labels, preds,  zero_division=0),
            "recall":    recall_score(labels, preds,     zero_division=0),
            "accuracy":  accuracy_score(labels, preds),
            # Youden's J = TPR − FPR = Sensitivity + Specificity − 1
            "youden":    recall_score(labels, preds, zero_division=0) -
                         (1 - precision_score(labels, preds, zero_division=1)),
        })
    df = pd.DataFrame(rows)

    metric = cfg.evaluation.sweep_metric
    if metric == "youden":
        best_idx = df["youden"].idxmax()
    elif metric == "f1":
        best_idx = df["f1"].idxmax()
    elif metric == "recall_priority":
        qualified = df[df["recall"] >= cfg.evaluation.min_recall]
        if qualified.empty:
            print(f"  Warning: no threshold achieves recall >= {cfg.evaluation.min_recall}."
                  " Falling back to youden.")
            best_idx = df["youden"].idxmax()
        else:
            best_idx = qualified["threshold"].idxmin()  # smallest threshold = highest recall
    else:
        raise ValueError(f"Unknown sweep_metric: {metric}")

    best = df.loc[best_idx]
    print(f"Optimal threshold ({metric}): {best['threshold']:.4f}  "
          f"| F1={best['f1']:.4f}  Recall={best['recall']:.4f}  "
          f"Precision={best['precision']:.4f}")

    _plot_threshold_sweep(df, best["threshold"])
    _plot_roc(fpr, tpr, roc_auc, best["threshold"], probs, labels)

    return float(best["threshold"]), df


# ── Full evaluation with optimal threshold ────────────────────────────────────

def evaluate(model, loader, device, threshold: float = None):
    """
    Run full evaluation on a DataLoader.

    Args:
        threshold: if None, the threshold sweep is run first to find the optimal one.

    Returns:
        dict with acc, f1, recall, precision, roc_auc, threshold_used
    """
    probs, labels = collect_probs(model, loader, device)

    if threshold is None:
        print("Running threshold sweep …")
        threshold, _ = find_optimal_threshold(probs, labels)
    else:
        fpr, tpr, _ = roc_curve(labels, probs)
        _plot_roc(fpr, tpr, auc(fpr, tpr), threshold, probs, labels)

    preds = (probs >= threshold).astype(int)

    results = {
        "threshold": threshold,
        "accuracy":  accuracy_score(labels, preds),
        "f1":        f1_score(labels, preds,        zero_division=0),
        "recall":    recall_score(labels, preds,     zero_division=0),
        "precision": precision_score(labels, preds,  zero_division=0),
        "roc_auc":   auc(*roc_curve(labels, probs)[:2]),
    }

    print("\nTest results:")
    for k, v in results.items():
        print(f"  {k:12s}: {v:.4f}" if isinstance(v, float) else f"  {k:12s}: {v}")

    _plot_confusion_matrix(labels, preds)
    return results


# ── Plots ─────────────────────────────────────────────────────────────────────

def _plot_threshold_sweep(df, best_t):
    plots = cfg.output.plots_dir
    os.makedirs(plots, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(df["threshold"], df["f1"],        label="F1")
    plt.plot(df["threshold"], df["recall"],    label="Recall")
    plt.plot(df["threshold"], df["precision"], label="Precision")
    plt.plot(df["threshold"], df["youden"],    label="Youden J", linestyle="--")
    plt.axvline(best_t, color="red", linestyle=":", label=f"Optimal t={best_t:.3f}")
    plt.xlabel("Threshold"); plt.ylabel("Score")
    plt.title("Threshold sweep"); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots, "threshold_sweep.png"))
    plt.close()
    print(f"  Threshold sweep plot saved.")


def _plot_roc(fpr, tpr, roc_auc, best_t, probs, labels):
    plots = cfg.output.plots_dir
    # Find the point on the ROC curve closest to best_t
    thresholds     = np.linspace(0.01, 0.99, 199)
    fpr_all, tpr_all, thresh_all = roc_curve(labels, probs)

    plt.figure()
    plt.plot(fpr_all, tpr_all, label=f"ROC (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")

    # Mark the operating point
    idx = np.argmin(np.abs(thresh_all - best_t))
    plt.scatter(fpr_all[idx], tpr_all[idx], color="red", zorder=5,
                label=f"Operating point (t={best_t:.3f})")

    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title("ROC Curve"); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots, "roc_curve.png"))
    plt.close()
    print(f"  ROC curve saved.")


def _plot_confusion_matrix(labels, preds):
    plots = cfg.output.plots_dir
    cm = confusion_matrix(labels, preds)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=["Normal", "Pneumonia"],
                yticklabels=["Normal", "Pneumonia"])
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(plots, "confusion_matrix.png"))
    plt.close()
    print(f"  Confusion matrix saved.")


def log_results(results: dict, experiment: str, model_name: str, notes: str = ""):
    csv_path = cfg.output.results_csv
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    row = {"experiment": experiment, "model": model_name, "notes": notes}
    row.update(results)
    df_new = pd.DataFrame([row])
    if os.path.exists(csv_path):
        df = pd.concat([pd.read_csv(csv_path), df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(csv_path, index=False)
    print(f"  Results logged → {csv_path}")
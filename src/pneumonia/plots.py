"""Plots saved to disk (no windows pop up, so this works on servers and in scripts)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_curve  # noqa: E402


def _save(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_history(history: dict, out_dir: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Val loss")
    plt.xlabel("Epoch"); plt.legend(); plt.title("Loss curve")
    _save(out_dir / "loss_curve.png")

    plt.figure()
    for key, name in [("val_auc", "Val AUC"), ("val_f1", "Val F1"),
                      ("val_recall", "Val recall"), ("val_precision", "Val precision")]:
        plt.plot(epochs, history[key], label=name)
    plt.xlabel("Epoch"); plt.legend(); plt.title("Validation metrics")
    _save(out_dir / "val_metrics.png")


def plot_threshold_sweep(sweep, threshold: float, metric: str, split_name: str, out_dir: Path) -> None:
    plt.figure(figsize=(9, 4))
    for col, name in [("f1", "F1"), ("recall", "Sensitivity"),
                      ("specificity", "Specificity"), ("precision", "Precision")]:
        plt.plot(sweep["threshold"], sweep[col], label=name)
    plt.plot(sweep["threshold"], sweep["youden"], label="Youden J", linestyle="--")
    plt.axvline(threshold, color="red", linestyle=":", label=f"Chosen t={threshold:.3f}")
    plt.xlabel("Threshold"); plt.ylabel("Score")
    plt.title(f"Threshold sweep on {split_name} - optimal by {metric}"); plt.legend()
    _save(out_dir / f"threshold_sweep_{split_name}.png")


def plot_confusion_matrix(labels, preds, split_name: str, out_dir: Path) -> None:
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    fig, ax = plt.subplots()
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Normal", "Pneumonia"])
    ax.set_yticks([0, 1], ["Normal", "Pneumonia"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix - {split_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    _save(out_dir / f"confusion_matrix_{split_name}.png")


def plot_roc(labels, probs, auc_value: float, sensitivity: float, specificity: float,
             threshold: float, split_name: str, out_dir: Path) -> None:
    fpr, tpr, _ = roc_curve(labels, probs)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc_value:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.scatter(1 - specificity, sensitivity, color="red", zorder=5,
                label=f"Operating point (t={threshold:.3f})")
    plt.xlabel("False positive rate (1 - specificity)"); plt.ylabel("True positive rate (sensitivity)")
    plt.title(f"ROC curve - {split_name}"); plt.legend()
    _save(out_dir / f"roc_curve_{split_name}.png")


def plot_roc_comparison(runs: dict, path: Path) -> None:
    plt.figure(figsize=(6, 5))
    for arch, run in runs.items():
        fpr, tpr, _ = roc_curve(run["test"]["labels"], run["test"]["probs"])
        plt.plot(fpr, tpr, label=f"{arch} (AUC {run['test']['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves on the test set"); plt.legend()
    _save(path)


def plot_gradcam_grid(rows: list, arch: str, path: Path) -> None:
    n = len(rows)
    fig, axes = plt.subplots(n, 2, figsize=(9, 3.2 * n), squeeze=False)
    for ax_row, (rgb, overlay, prob, pred, true) in zip(axes, rows):
        color = "green" if pred == true else "red"
        ax_row[0].imshow(rgb, cmap="gray")
        ax_row[0].set_title(f"True: {true}", fontsize=9)
        ax_row[1].imshow(overlay)
        ax_row[1].set_title(f"GradCAM | P(pneumonia)={prob:.2f} | Pred: {pred}", fontsize=9, color=color)
        for ax in ax_row:
            ax.axis("off")
    fig.suptitle(f"GradCAM ({arch}) - where the model looks\nRed = high attention, Blue = low attention",
                 fontsize=11)
    plt.tight_layout()
    _save(path)

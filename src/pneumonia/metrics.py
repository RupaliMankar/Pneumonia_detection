"""Metrics, threshold selection and confidence intervals (pure numpy/sklearn, no plotting)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

log = logging.getLogger(__name__)


def binary_metrics(labels, preds) -> dict:
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0          # recall / sensitivity
    spec = tn / (tn + fp) if (tn + fp) else 0.0          # specificity
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    return dict(accuracy=(tp + tn) / len(labels), precision=prec, recall=sens,
                specificity=spec, f1=f1, youden=sens + spec - 1)


def find_optimal_threshold(probs, labels, metric: str = "youden", min_recall: float = 0.90):
    """
    Sweep thresholds 0.01→0.99 and pick the best by `metric`.
    Call this on the VALIDATION set only, never on the test set.

      'youden'          → maximise sensitivity + specificity − 1
      'f1'              → maximise F1
      'recall_priority' → HIGHEST threshold that still keeps recall >= min_recall
                          (fewest false alarms while meeting the recall target)

    Returns (threshold, sweep DataFrame).
    """
    thresholds = np.linspace(0.01, 0.99, 197)
    df = pd.DataFrame([{"threshold": round(float(t), 4),
                        **binary_metrics(labels, (probs >= t).astype(int))}
                       for t in thresholds])

    if metric == "youden":
        best_idx = df["youden"].idxmax()
    elif metric == "f1":
        best_idx = df["f1"].idxmax()
    elif metric == "recall_priority":
        qualified = df[df["recall"] >= min_recall]
        if qualified.empty:
            log.warning("No threshold reaches recall >= %s. Falling back to youden.", min_recall)
            best_idx = df["youden"].idxmax()
        else:
            best_idx = qualified["threshold"].idxmax()
    else:
        raise ValueError(f"Unknown sweep_metric: {metric}")

    return float(df.loc[best_idx, "threshold"]), df


def bootstrap_ci(labels, probs, preds, n: int = 1000, seed: int = 0) -> dict:
    """95% bootstrap confidence intervals for AUC, sensitivity and specificity."""
    rng = np.random.default_rng(seed)
    out = {"auc": [], "recall": [], "specificity": []}
    for _ in range(n):
        i = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[i])) < 2:
            continue
        m = binary_metrics(labels[i], preds[i])
        out["auc"].append(roc_auc_score(labels[i], probs[i]))
        out["recall"].append(m["recall"])
        out["specificity"].append(m["specificity"])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}

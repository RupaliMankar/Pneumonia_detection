"""Evaluate a model on a data loader."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from sklearn.metrics import roc_auc_score

from . import plots
from .metrics import binary_metrics, bootstrap_ci, find_optimal_threshold
from .train import predict

log = logging.getLogger(__name__)


def evaluate(model, loader, device, cfg: SimpleNamespace, split_name: str,
             threshold: float | None = None, plots_dir: Path | None = None) -> dict:
    """
    threshold=None → tune the threshold on THIS split (use only for validation).
    threshold=t    → apply a threshold chosen elsewhere (use for test).
    """
    probs, labels, _ = predict(model, loader, device)

    if threshold is None:
        threshold, sweep = find_optimal_threshold(probs, labels, cfg.evaluation.sweep_metric,
                                                  cfg.evaluation.min_recall)
        log.info("Optimal threshold on %s (%s): %.4f", split_name, cfg.evaluation.sweep_metric, threshold)
        if plots_dir:
            plots.plot_threshold_sweep(sweep, threshold, cfg.evaluation.sweep_metric, split_name, plots_dir)
    else:
        log.info("Using threshold chosen on validation: %.4f", threshold)

    preds = (probs >= threshold).astype(int)
    m = binary_metrics(labels, preds)
    auc_value = float(roc_auc_score(labels, probs))
    ci = bootstrap_ci(labels, probs, preds, n=cfg.evaluation.bootstrap_samples)

    log.info("%s RESULTS (n=%d, threshold=%.4f)\n"
             "  Accuracy    : %.4f\n"
             "  Sensitivity : %.4f   95%% CI %.3f-%.3f\n"
             "  Specificity : %.4f   95%% CI %.3f-%.3f\n"
             "  Precision   : %.4f\n  F1          : %.4f\n"
             "  ROC AUC     : %.4f   95%% CI %.3f-%.3f",
             split_name.upper(), len(labels), threshold, m["accuracy"],
             m["recall"], *ci["recall"], m["specificity"], *ci["specificity"],
             m["precision"], m["f1"], auc_value, *ci["auc"])

    if plots_dir:
        plots.plot_confusion_matrix(labels, preds, split_name, plots_dir)
        plots.plot_roc(labels, probs, auc_value, m["recall"], m["specificity"],
                       threshold, split_name, plots_dir)

    return {**m, "roc_auc": auc_value, "threshold": threshold,
            "auc_ci": ci["auc"], "recall_ci": ci["recall"], "specificity_ci": ci["specificity"],
            "n": int(len(labels)), "labels": labels, "probs": probs}

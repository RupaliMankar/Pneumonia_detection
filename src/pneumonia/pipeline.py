"""End-to-end experiment: train → pick best epoch → tune threshold on val → test once → save."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from . import __version__
from .config import for_architecture, lung_crop_enabled
from .data import get_dataloaders
from .evaluate import evaluate
from .models import get_model
from .plots import plot_history, plot_roc_comparison
from .train import fit
from .utils import get_device, set_seed

log = logging.getLogger(__name__)

SCALARS = ("accuracy", "precision", "recall", "specificity", "f1", "youden", "roc_auc", "threshold", "n")


def _scalars(result: dict) -> dict:
    """The JSON-safe part of an evaluation result (no arrays)."""
    out = {k: float(result[k]) for k in SCALARS}
    out.update(auc_ci=list(result["auc_ci"]), recall_ci=list(result["recall_ci"]),
               specificity_ci=list(result["specificity_ci"]))
    return out


def save_model_card(cfg, arch, class_names, val, test, weights_path, best_val_auc, finetuned) -> Path:
    """The API reads this file: it tells it which model to build and which threshold to use."""
    card = {
        "architecture": arch,
        "weights_file": Path(weights_path).name,
        "img_size": cfg.data.img_size,
        "dropout": cfg.model.dropout,
        "class_names": [c.capitalize() if c.isupper() else c for c in class_names],
        "threshold": test["threshold"],                  # chosen on validation, applied to test
        "threshold_metric": cfg.evaluation.sweep_metric,
        "best_val_auc": best_val_auc,
        "finetuned": finetuned,
        "metrics": {"validation": _scalars(val), "test": _scalars(test)},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_version": __version__,
        # if set, new images must be cropped the same way before prediction
        "lung_crop": vars(cfg.preprocessing) if lung_crop_enabled(cfg) else None,
    }
    path = Path(cfg.output.models_dir) / f"{arch}.json"
    path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return path


def log_results(cfg, arch, finetuned, val, test, experiment, notes="") -> pd.DataFrame:
    t = cfg.training
    row = {
        "Experiment": experiment, "Model": arch,
        "Weighted_Sampler": t.weighted_sampling,
        "Pos_Weight": t.use_pos_weight and not t.weighted_sampling,
        "Lung_Crop": lung_crop_enabled(cfg),
        "Finetune": f"{t.unfreeze} x{t.finetune_epochs}" if finetuned else "none",
        "Threshold(val)": round(test["threshold"], 4),
        "Val_AUC": val["roc_auc"], "Test_Acc": test["accuracy"],
        "Test_Sensitivity": test["recall"], "Test_Specificity": test["specificity"],
        "Test_F1": test["f1"], "Test_AUC": test["roc_auc"], "Notes": notes,
    }
    csv_path = Path(cfg.output.results_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if csv_path.exists():
        df = pd.concat([pd.read_csv(csv_path), df], ignore_index=True)
    df.to_csv(csv_path, index=False)
    return df


def run_experiment(cfg: SimpleNamespace, arch: str, experiment: str | None = None,
                   notes: str = "", gradcam: bool = True) -> dict:
    cfg = for_architecture(cfg, arch)
    set_seed(cfg.data.random_seed)            # same data order for every model → fair comparison
    device = get_device()
    log.info("=" * 70 + "\n  %s on %s\n" + "=" * 70, arch, device)

    plots_dir = Path(cfg.output.plots_dir) / arch
    weights_path = Path(cfg.output.models_dir) / f"best_{arch}.pth"
    Path(cfg.output.models_dir).mkdir(parents=True, exist_ok=True)

    loaders = get_dataloaders(cfg)
    model = get_model(arch, cfg.model.pretrained, cfg.model.dropout, cfg.data.img_size).to(device)

    history, best_auc, finetuned = fit(model, arch, loaders, cfg, device, weights_path)
    plot_history(history, plots_dir)

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    log.info("Best %s (val AUC %.4f) loaded from %s", arch, best_auc, weights_path)

    log.info("=== VALIDATION SET: threshold selection ===")
    val = evaluate(model, loaders.val, device, cfg, "val", plots_dir=plots_dir)
    log.info("=== TEST SET: final evaluation, no tuning ===")
    test = evaluate(model, loaders.test, device, cfg, "test", threshold=val["threshold"],
                    plots_dir=plots_dir)

    card = save_model_card(cfg, arch, loaders.class_names, val, test, weights_path, best_auc, finetuned)
    log.info("Model card saved → %s", card)
    log_df = log_results(cfg, arch, finetuned, val, test, experiment or f"exp_{arch}", notes)

    if gradcam:
        try:
            from .explain import save_gradcam_grid
            save_gradcam_grid(model, arch, loaders.test.dataset, device, test["threshold"],
                              plots_dir / "gradcam_grid.png")
        except Exception:                      # explainability must never break a finished training run
            log.exception("GradCAM grid could not be created")

    return dict(arch=arch, model=model, history=history, val=val, test=test, log=log_df)


def compare_models(cfg: SimpleNamespace, archs: list[str]) -> pd.DataFrame:
    """Train every architecture with identical data, split, seed and settings."""
    runs = {a: run_experiment(cfg, a, experiment=f"cmp_{a}", notes="model comparison") for a in archs}

    rows = []
    for arch, run in runs.items():
        t = run["test"]
        rows.append({"Model": arch, "AUC": t["roc_auc"],
                     "AUC 95% CI": f"{t['auc_ci'][0]:.3f}-{t['auc_ci'][1]:.3f}",
                     "Sensitivity": t["recall"], "Specificity": t["specificity"],
                     "F1": t["f1"], "Accuracy": t["accuracy"], "Threshold": t["threshold"]})
    table = pd.DataFrame(rows).set_index("Model").sort_values("AUC", ascending=False)

    out = Path(cfg.output.plots_dir)
    table.to_csv(out.parent / "comparison.csv")
    plot_roc_comparison(runs, out / "roc_comparison.png")
    return table

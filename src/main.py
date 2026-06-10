import os
import torch

from src.config_loader import cfg
from src.model import get_model
from src.dataset import get_dataloaders
from src.train import train_model
from src.evaluate import evaluate, log_results




# set-up DEVICE to run on GPU if avaialble
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("---->>>> Using device:", DEVICE)

#----setting up data paths and output paths------
# create output folders
os.makedirs(cfg.output.models_dir, exist_ok=True)
os.makedirs(cfg.output.plots_dir, exist_ok=True)

# path for base directory
base_dir = cfg.data.base_dir

# ── Hyperparameters (all read from config) ───────────────────────────────────
#EPOCHS            = cfg.training.epochs
WEIGHTED_SAMPLING = cfg.training.weighted_sampling

# ── Data ─────────────────────────────────────────────────────────────────────
train_loader, val_loader, test_loader, class_names, pos_weight = get_dataloaders(
    base_dir, weighted_sampling=WEIGHTED_SAMPLING
)
print(f"Classes: {class_names}")

# ── Model ─────────────────────────────────────────────────────────────────────
model = get_model().to(DEVICE)

# ── Train ─────────────────────────────────────────────────────────────────────
history = train_model(model, train_loader, val_loader, DEVICE, pos_weight)

# ── Load best model ───────────────────────────────────────────────────────────
best_path = os.path.join(cfg.output.models_dir, cfg.output.best_model_name)
model.load_state_dict(torch.load(best_path, map_location=DEVICE))
print(f"\nBest model loaded from {best_path}")

# ── Evaluate on test set (threshold sweep runs automatically) ─────────────────
print("\n=== TEST SET EVALUATION ===")
test_results = evaluate(model, test_loader, DEVICE)

# ── Evaluate on val set ───────────────────────────────────────────────────────
print("\n=== VALIDATION SET EVALUATION ===")
val_results = evaluate(model, val_loader, DEVICE,
                                     threshold=test_results['threshold'])

# ── Log results ───────────────────────────────────────────────────────────────
log_df = log_results(test_results,
                     experiment="exp_01", model_name=cfg.model.architecture, notes="baseline run")
#log_results(results: dict, experiment: str, model_name: str, notes: str = ""):
print(log_df)

print("\n✅ Full pipeline completed")

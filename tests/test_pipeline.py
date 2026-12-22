"""End-to-end: tiny fake dataset → train → files on disk → load for inference → API."""
import io
import json

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from pneumonia.api.main import create_app
from pneumonia.config import load_config
from pneumonia.data import get_dataloaders
from pneumonia.inference import Predictor
from pneumonia.pipeline import run_experiment
from pneumonia.utils import patient_id
from tests.conftest import make_fake_dataset, png_bytes


@pytest.fixture()
def cfg(tmp_dir):
    make_fake_dataset(tmp_dir / "data" / "chest_xray")
    return load_config("config.yaml", [
        f"data.base_dir={tmp_dir / 'data' / 'chest_xray'}",
        "data.batch_size=16", "data.num_workers=0",
        "training.epochs=1", "training.finetune_epochs=1", "model.pretrained=false",
        "evaluation.bootstrap_samples=20",
        f"output.models_dir={tmp_dir / 'models'}",
        f"output.plots_dir={tmp_dir / 'plots'}",
        f"output.results_csv={tmp_dir / 'results.csv'}",
    ])


def test_split_keeps_every_patient_on_one_side(cfg):
    loaders = get_dataloaders(cfg)
    full = loaders.train.dataset.dataset                       # ImageFolder behind the Subset
    train_p = {patient_id(full.samples[i][0]) for i in loaders.train.dataset.indices}
    val_p = {patient_id(full.samples[i][0]) for i in loaders.val.dataset.indices}
    assert train_p and val_p and not (train_p & val_p)


def test_val_and_test_loaders_do_not_shuffle(cfg):
    loaders = get_dataloaders(cfg)
    first = [b[1].tolist() for b in loaders.test]
    again = [b[1].tolist() for b in loaders.test]
    assert first == again


def test_train_then_serve(cfg, tmp_dir, monkeypatch):
    run = run_experiment(cfg, "ResNet18")

    models_dir = tmp_dir / "models"
    card = json.loads((models_dir / "ResNet18.json").read_text())
    assert (models_dir / "best_ResNet18.pth").exists()
    assert card["architecture"] == "ResNet18" and card["finetuned"] is True
    assert card["class_names"] == ["Normal", "Pneumonia"]
    assert card["threshold"] == pytest.approx(run["val"]["threshold"])       # tuned on validation
    assert card["metrics"]["test"]["threshold"] == pytest.approx(card["threshold"])
    assert (tmp_dir / "results.csv").exists()
    for name in ("loss_curve.png", "confusion_matrix_test.png", "roc_curve_test.png", "gradcam_grid.png"):
        assert (tmp_dir / "plots" / "ResNet18" / name).exists(), name

    # the saved checkpoint must reproduce the trained model's output exactly
    predictor = Predictor.load(models_dir, "ResNet18", "cpu")
    img = Image.open(io.BytesIO(png_bytes(seed=7))).convert("RGB")
    served = predictor.predict(img)["probability"]
    x = predictor.transform(img).unsqueeze(0)
    run["model"].cpu().eval()
    with torch.no_grad():
        direct = float(torch.sigmoid(run["model"](x)).item())
    assert served == pytest.approx(direct, abs=1e-5)

    # the API loads the same files from disk at startup
    monkeypatch.setenv("PNEUMONIA_MODEL_DIR", str(models_dir))
    monkeypatch.setenv("PNEUMONIA_ARCH", "ResNet18")
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["model_loaded"] is True
        r = client.post("/predict", files={"file": ("x.png", png_bytes(), "image/png")})
        assert r.status_code == 200 and r.json()["threshold"] == pytest.approx(card["threshold"])

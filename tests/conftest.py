import io
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pneumonia.inference import Predictor
from pneumonia.models import get_model


def png_bytes(size=64, seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    img = Image.fromarray(rng.integers(0, 255, (size, size), dtype=np.uint8)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_fake_dataset(root: Path) -> None:
    """Tiny dataset with the real folder layout and file-name patterns."""
    rng = np.random.default_rng(0)

    def save(path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (64, 64), dtype=np.uint8)).convert("RGB").save(path)

    for p in range(24):                                   # NORMAL: 24 patients x 2 images
        for k in (1, 2):
            save(root / "train" / "NORMAL" / f"IM-{p:04d}-{k:04d}.jpeg")
    for p in range(40):                                   # PNEUMONIA: 40 patients x 2 images
        for k in (1, 2):
            save(root / "train" / "PNEUMONIA" / f"person{p}_bacteria_{k}.jpeg")
    for cls, pattern in (("NORMAL", "IM-9{:03d}-0001"), ("PNEUMONIA", "person9{:03d}_virus_1")):
        for i in range(12):
            save(root / "test" / cls / f"{pattern.format(i)}.jpeg")


@pytest.fixture()
def tmp_dir():
    path = Path(tempfile.mkdtemp(prefix="pneu_test_"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(scope="session")
def predictor() -> Predictor:
    """A randomly initialised (untrained) model: enough to test the API plumbing."""
    meta = {"architecture": "SimpleCNN", "img_size": 224, "threshold": 0.5,
            "class_names": ["Normal", "Pneumonia"], "dropout": 0.5, "threshold_metric": "youden",
            "metrics": {"test": {"roc_auc": 0.5}}}
    return Predictor(get_model("SimpleCNN", pretrained=False), meta, "cpu")

"""Load a trained model once and use it to classify single images (used by the API)."""
from __future__ import annotations

import io
import json
import logging
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import eval_transform
from .explain import gradcam_heatmap, overlay_heatmap
from .models import get_model
from .utils import get_device

log = logging.getLogger(__name__)


def meta_path(model_dir: str | Path, arch: str) -> Path:
    return Path(model_dir) / f"{arch}.json"


class Predictor:
    """
    Wraps a trained model plus its "model card" (architecture, image size, decision threshold).
    The threshold comes from the validation set at training time, so the API uses the same
    operating point that was evaluated, not a fixed 0.5.
    """

    def __init__(self, model: torch.nn.Module, meta: dict, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.meta = meta
        self.arch: str = meta["architecture"]
        self.threshold = float(meta["threshold"])
        self.class_names: list[str] = meta["class_names"]
        self.img_size = int(meta["img_size"])
        self.transform = eval_transform(self.img_size)
        self.cropper = None
        if meta.get("lung_crop"):          # trained on lung crops: new images need the same crop
            from .lungcrop import LungCropper
            self.cropper = LungCropper(meta["lung_crop"], self.device)
        self._lock = threading.Lock()      # hooks and the model are shared between requests

    @classmethod
    def load(cls, model_dir: str | Path, arch: str, device: str | None = None) -> "Predictor":
        card = meta_path(model_dir, arch)
        if not card.exists():
            raise FileNotFoundError(
                f"No trained {arch} model found ({card} is missing). Train one first: "
                f"python scripts/train.py --arch {arch}")
        meta = json.loads(card.read_text(encoding="utf-8"))
        weights = Path(model_dir) / meta["weights_file"]
        if not weights.exists():
            raise FileNotFoundError(f"Weights file {weights} is missing")

        device = get_device(device)
        model = get_model(arch, pretrained=False,            # weights come from our checkpoint
                          dropout=meta.get("dropout", 0.5), img_size=meta["img_size"])
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        log.info("Loaded %s from %s on %s (threshold %.4f)", arch, weights, device, meta["threshold"])
        return cls(model, meta, device)

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    def _result(self, prob: float) -> dict:
        label = self.class_names[1] if prob >= self.threshold else self.class_names[0]
        return {"prediction": label, "probability": prob, "threshold": self.threshold,
                "architecture": self.arch}

    def _crop(self, image: Image.Image) -> Image.Image:
        return self.cropper(image) if self.cropper else image

    def predict(self, image: Image.Image, already_cropped: bool = False) -> dict:
        x = self._tensor(image if already_cropped else self._crop(image))
        with self._lock, torch.no_grad():
            prob = float(torch.sigmoid(self.model(x)).item())
        return self._result(prob)

    def explain(self, image: Image.Image) -> tuple[bytes, dict]:
        """GradCAM overlay as PNG bytes, plus the prediction."""
        image = self._crop(image)          # the heatmap is drawn on what the model saw
        x = self._tensor(image)
        base = np.asarray(image.convert("RGB").resize((self.img_size, self.img_size)),
                          dtype=np.float32) / 255.0
        with self._lock:
            heat = gradcam_heatmap(self.model, self.arch, x)
            with torch.no_grad():
                prob = float(torch.sigmoid(self.model(x)).item())
        buf = io.BytesIO()
        Image.fromarray(overlay_heatmap(base, heat)).save(buf, format="PNG")
        return buf.getvalue(), self._result(prob)

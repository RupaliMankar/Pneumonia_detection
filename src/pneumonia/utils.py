"""Small helpers shared by training and inference."""
from __future__ import annotations

import os
import random
import re
from pathlib import Path

import numpy as np
import torch

CLASSES = ["NORMAL", "PNEUMONIA"]          # index 0 / 1, same order as ImageFolder
IMG_EXTS = {".jpeg", ".jpg", ".png"}


def set_seed(seed: int) -> None:
    """Make runs repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def list_images(folder: str | Path) -> list[str]:
    """Only real image files (ignores hidden files such as .DS_Store)."""
    return sorted(f for f in os.listdir(folder) if Path(f).suffix.lower() in IMG_EXTS)


def patient_id(path: str | Path) -> str:
    """
    Filenames encode the patient:
      PNEUMONIA: person1_bacteria_1.jpeg   -> person1
      NORMAL   : IM-0115-0001.jpeg         -> IM-0115
                 NORMAL2-IM-0927-0001.jpeg -> NORMAL2-IM-0927
    The class folder name is added so IDs from the two folders never collide.
    """
    path = Path(path)
    stem, cls = path.stem, path.parent.name
    m = re.match(r"(person\d+)", stem)
    pid = m.group(1) if m else re.sub(r"-\d+$", "", stem)
    return f"{cls}/{pid}"

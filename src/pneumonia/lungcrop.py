"""
Crop each X-ray to the lungs, using a pretrained lung segmentation model.

Why: a classifier can cheat by reading things outside the lungs (corner letters, arms,
body shape). Cropping removes much of that area (not all of it).

The same code is used to crop the dataset before training and to crop a new image
in the API, so the model always sees the same kind of picture.

`p` below is the `preprocessing` section of config.yaml.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage          # used to remove small false "lung" blobs
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm         # progress bar

from .config import crop_settings
from .utils import CLASSES, get_device, list_images

SEG_SIZE = 512                     # the segmentation model works on 512 x 512 images
SEG_BATCH = 16                     # images per batch (lower it if the GPU runs out of memory)


def load_segmenter(device):
    """Load the pretrained segmentation model (weights download on first use)."""
    try:
        import torchxrayvision as xrv
    except ImportError as exc:
        raise ImportError('Lung cropping needs torchxrayvision: pip install -e ".[lungcrop]"') from exc
    return xrv.baseline_models.chestx_det.PSPNet().to(device).eval()   # we only use it, never train it


def pad_to_square(gray):
    """
    Add black borders so that width == height, without stretching the image.
    Returns the square image and how far the original was shifted (left, top).
    """
    w, h = gray.size
    side = max(w, h)
    left, top = (side - w) // 2, (side - h) // 2
    square = Image.new("L", (side, side), 0)      # "L" = grayscale, 0 = black
    square.paste(gray, (left, top))
    return square, left, top


def seg_input(gray):
    """Prepare one grayscale image for the segmentation model: tensor (1, 512, 512) and padding info."""
    import torchxrayvision as xrv

    square, pad_left, pad_top = pad_to_square(gray)
    small = np.array(square.resize((SEG_SIZE, SEG_SIZE)))
    # The model expects pixel values in about [-1024, 1024]
    x = torch.from_numpy(xrv.datasets.normalize(small, 255)).unsqueeze(0)
    # Remember how the image was padded, to map the result back to the original
    info = torch.tensor([square.size[0], pad_left, pad_top], dtype=torch.float32)
    return x, info


class SegInput(Dataset):
    """
    Loads X-rays one by one and prepares them for the segmentation model.
    Used inside a DataLoader, so the CPU prepares the next images while the GPU is busy.
    """

    def __init__(self, folder, files):
        self.folder, self.files = folder, files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return seg_input(Image.open(os.path.join(self.folder, self.files[i])).convert("L"))


@torch.no_grad()                                  # no gradients needed: faster, less memory
def lung_masks(seg, x, threshold):
    """
    x: a batch of prepared images, shape (batch, 1, 512, 512).
    Returns True/False masks of shape (batch, 2, 512, 512): [left lung, right lung].
    """
    wanted = [seg.targets.index("Left Lung"), seg.targets.index("Right Lung")]
    device = next(seg.parameters()).device
    probs = torch.sigmoid(seg(x.to(device)))      # one probability map per body part
    return (probs[:, wanted] > threshold).cpu().numpy()


def largest_blob(mask):
    """Keep only the biggest connected region of a True/False mask."""
    labelled, n = ndimage.label(mask)             # gives every separate region a number
    if n == 0:
        return mask
    sizes = np.bincount(labelled.ravel())[1:]     # [1:] skips the background (number 0)
    return labelled == (np.argmax(sizes) + 1)


def box_from_masks(masks, side, pad_left, pad_top, min_lung_area):
    """
    Turn the two lung masks of ONE image into one box (x0, y0, x1, y1) in the
    ORIGINAL image's pixels, or None if the segmentation does not look trustworthy.
    """
    lungs = [largest_blob(m) for m in masks]      # ignore small false blobs

    # A lung that is missing or far too small
    if any(m.mean() < min_lung_area for m in lungs):
        return None

    # If one lung is much smaller than the other, part of it was probably missed
    areas = [m.sum() for m in lungs]
    if min(areas) < 0.35 * max(areas):
        return None

    ys, xs = np.where(lungs[0] | lungs[1])        # all pixels of either lung

    # A very small box means something went wrong
    if (xs.max() - xs.min()) < 0.35 * SEG_SIZE or (ys.max() - ys.min()) < 0.25 * SEG_SIZE:
        return None

    # Convert from 512 x 512 coordinates back to the original image
    scale = side / SEG_SIZE
    return (xs.min() * scale - pad_left, ys.min() * scale - pad_top,
            (xs.max() + 1) * scale - pad_left, (ys.max() + 1) * scale - pad_top)


def add_margin_and_square(box, margin):
    """
    Enlarge the box by `margin` on every side, then make it square around its centre.
    The margin keeps the rib edges and the lower lung corners inside the picture.
    """
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)   # use the longer side
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2             # centre of the lungs
    left, top = round(cx - side / 2), round(cy - side / 2)
    side = round(side)
    return left, top, left + side, top + side


def trim_black_borders(gray, dark=10):
    """Fallback: cut away rows and columns that are almost completely black."""
    a = np.array(gray)
    rows = np.where(a.mean(axis=1) > dark)[0]
    cols = np.where(a.mean(axis=0) > dark)[0]
    if len(rows) == 0 or len(cols) == 0:              # completely dark image: keep as is
        return gray
    return gray.crop((int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))


def finish_crop(gray, box, p):
    """
    Cut the final square picture out of the original image.
    Returns (cropped image, method) where method is "lung" or "fallback".
    """
    if box is None:
        result, _, _ = pad_to_square(trim_black_borders(gray))
        method = "fallback"
    else:
        result = gray.crop(add_margin_and_square(box, p.margin))   # outside the image = black
        method = "lung"
    return result.resize((p.saved_size, p.saved_size), Image.LANCZOS), method


class LungCropper:
    """Crop one image at a time (used by the API and scripts/predict.py)."""

    def __init__(self, settings: dict, device):
        self.p = SimpleNamespace(**settings)
        self.seg = load_segmenter(device)

    def __call__(self, image: Image.Image) -> Image.Image:
        gray = image.convert("L")
        x, info = seg_input(gray)
        masks = lung_masks(self.seg, x.unsqueeze(0), self.p.mask_threshold)[0]
        side, pad_left, pad_top = info.tolist()
        box = box_from_masks(masks, side, pad_left, pad_top, self.p.min_lung_area)
        return finish_crop(gray, box, self.p)[0]


def build_cropped_dataset(cfg) -> pd.DataFrame:
    """
    Copy the train/val/test folder structure, saving cropped images.
    File names stay the same, so patient_id() still works.

    If the run is interrupted, running it again continues with the folders
    that are not finished yet (one small log file is saved per folder).
    """
    p = cfg.preprocessing
    source, target = Path(cfg.data.base_dir), Path(p.cropped_dir)
    if source.resolve() == target.resolve():
        raise ValueError("preprocessing.cropped_dir must be different from data.base_dir")

    logs_dir = target / "logs"
    log_path = target / "crop_log.csv"
    done_path = target / "done.txt"
    settings_path = target / "settings.txt"
    settings = crop_settings(p)

    # Skip the work if a finished copy with the SAME settings already exists
    if done_path.exists() and done_path.read_text() == settings:
        print("Cropped dataset already exists. Skipping.")
        return pd.read_csv(log_path)

    # Settings changed since the last run: start again from zero
    target.mkdir(parents=True, exist_ok=True)
    if settings_path.exists() and settings_path.read_text() != settings:
        shutil.rmtree(logs_dir, ignore_errors=True)
        done_path.unlink(missing_ok=True)
    logs_dir.mkdir(exist_ok=True)
    settings_path.write_text(settings)

    device = get_device()
    print("Running the segmentation model on:", device)    # "cpu" here means it will be slow
    seg, parts = load_segmenter(device), []

    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            group_log = logs_dir / f"{split}_{cls}.csv"
            if group_log.exists():                         # this folder was finished before
                parts.append(pd.read_csv(group_log))
                print(f"{split}/{cls}: already done.")
                continue

            in_dir, out_dir = source / split / cls, target / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            files = list_images(in_dir)

            loader = DataLoader(SegInput(str(in_dir), files), batch_size=SEG_BATCH,
                                num_workers=cfg.data.num_workers)
            rows, k = [], 0
            for x, info in tqdm(loader, desc=f"{split}/{cls}"):
                masks = lung_masks(seg, x, p.mask_threshold)       # masks for the whole batch
                for m, (side, pad_left, pad_top) in zip(masks, info.tolist()):
                    name = files[k]
                    k += 1
                    gray = Image.open(in_dir / name).convert("L")   # full-size original
                    box = box_from_masks(m, side, pad_left, pad_top, p.min_lung_area)
                    image, method = finish_crop(gray, box, p)
                    image.save(out_dir / name, quality=95)
                    rows.append({"split": split, "class": cls, "file": name, "method": method})

            part = pd.DataFrame(rows)
            part.to_csv(group_log, index=False)            # written last = this folder is finished
            parts.append(part)

    log_df = pd.concat(parts, ignore_index=True)
    log_df.to_csv(log_path, index=False)
    done_path.write_text(settings)                         # written last = everything finished
    return log_df

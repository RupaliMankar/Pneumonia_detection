"""Hide parts of each test X-ray and see how much the model still gets right.

Run from the project folder:  python scripts/shortcut_test.py --arch ResNet18
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score

from pneumonia.inference import Predictor

parser = argparse.ArgumentParser()
parser.add_argument("--arch", default="ResNet18")
parser.add_argument("--test-dir", default="data/chest_xray/test")
parser.add_argument("--model-dir", default="outputs/models")
parser.add_argument("--border", type=float, default=0.15, help="border width as a fraction of the image")
args = parser.parse_args()

predictor = Predictor.load(args.model_dir, args.arch)
SIZE = predictor.img_size

# lung segmentation is optional: without torchxrayvision only the border tests run
try:
    import torchxrayvision as xrv
    segmenter = xrv.baseline_models.chestx_det.PSPNet().to(predictor.device).eval()
except ImportError:
    segmenter = None
    print("torchxrayvision is not installed: skipping the lung tests")


def lung_boxes(img):
    """A box mask (SIZE x SIZE, True = lung) around each lung, or None if a lung is not found."""
    gray = np.asarray(img.convert("L").resize((512, 512)), dtype=np.float32)
    x = torch.from_numpy(xrv.datasets.normalize(gray, 255))[None, None].to(predictor.device)
    with torch.no_grad():
        out = torch.sigmoid(segmenter(x))[0].cpu().numpy()
    boxes = np.zeros((512, 512), dtype=bool)
    for name in ("Left Lung", "Right Lung"):
        blobs, n = ndimage.label(out[segmenter.targets.index(name)] > 0.5)
        if n == 0:
            return None
        largest = 1 + np.argmax(np.bincount(blobs.ravel())[1:])
        boxes[ndimage.find_objects(blobs)[largest - 1]] = True    # box around the largest blob
    return np.asarray(Image.fromarray(boxes).resize((SIZE, SIZE), Image.NEAREST), dtype=bool)


def hide(img, mask):
    """Paint the masked pixels with the image's average grey."""
    pixels = np.array(img)
    pixels[mask] = int(pixels.mean())
    return Image.fromarray(pixels)


b = int(SIZE * args.border)
frame = np.ones((SIZE, SIZE), dtype=bool)
frame[b:-b, b:-b] = False                        # True on the outer border only

probs, labels, skipped = {}, [], 0
# a model trained on crops must be tested on the cropped test folder
if predictor.cropper and not Path(args.test_dir).parent.joinpath("done.txt").exists():
    parser.error("this model uses lung cropping: add --test-dir data/chest_xray_lungcrop/test")
files = [(p, label) for label, folder in enumerate(["NORMAL", "PNEUMONIA"])
         for p in sorted(Path(args.test_dir, folder).glob("*.jpeg"))]

for i, (path, label) in enumerate(files, 1):
    img = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    versions = {"original": img, "border hidden": hide(img, frame), "only border": hide(img, ~frame)}
    if segmenter is not None:
        lungs = lung_boxes(Image.open(path))
        if lungs is None:                        # keep all tests on the same images
            skipped += 1
            continue
        versions["lungs hidden"] = hide(img, lungs)
        versions["only lungs"] = hide(img, ~lungs)
        if len(labels) < 6:                      # save a few pictures to check by eye
            out_dir = Path("outputs/shortcut_test")
            out_dir.mkdir(parents=True, exist_ok=True)
            strip = Image.new("RGB", (SIZE * len(versions), SIZE))
            for k, v in enumerate(versions.values()):
                strip.paste(v, (k * SIZE, 0))
            strip.save(out_dir / f"example_{len(labels) + 1}.png")
    for name, version in versions.items():
        probs.setdefault(name, []).append(predictor.predict(version, already_cropped=True)["probability"])
    labels.append(label)
    if i % 100 == 0:
        print(f"{i}/{len(files)} images done")

y = np.array(labels)
print(f"\n{args.arch}: {len(y)} images ({skipped} skipped, lungs not found), threshold {predictor.threshold}")
print(f"{'test':<15}{'AUC':>7}{'sensitivity':>13}{'specificity':>13}")
for name, p in probs.items():
    called = np.array(p) >= predictor.threshold
    print(f"{name:<15}{roc_auc_score(y, p):>7.3f}{called[y == 1].mean():>13.3f}{(~called[y == 0]).mean():>13.3f}")

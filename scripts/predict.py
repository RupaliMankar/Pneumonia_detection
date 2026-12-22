"""Classify one X-ray from the command line (no server needed).

Example:
  python scripts/predict.py path/to/xray.jpeg --arch ResNet18
  python scripts/predict.py path/to/xray.jpeg --heatmap heatmap.png
"""
import argparse
import json

from PIL import Image

from pneumonia.inference import Predictor
from pneumonia.models import ARCHITECTURES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image")
    parser.add_argument("--arch", default="ResNet18", choices=ARCHITECTURES)
    parser.add_argument("--model-dir", default="outputs/models")
    parser.add_argument("--heatmap", help="also save a GradCAM overlay PNG to this path")
    args = parser.parse_args()

    predictor = Predictor.load(args.model_dir, args.arch)
    image = Image.open(args.image)
    if args.heatmap:
        png, result = predictor.explain(image)
        with open(args.heatmap, "wb") as f:
            f.write(png)
    else:
        result = predictor.predict(image)
    print(json.dumps(result, indent=2))
    print("Research prototype - not a medical device.")


if __name__ == "__main__":
    main()

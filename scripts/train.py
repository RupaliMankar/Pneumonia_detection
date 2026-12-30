"""Train and evaluate one model, or compare several.

Examples:
  python scripts/train.py                              # model from config.yaml
  python scripts/train.py --arch EfficientNetB0
  python scripts/train.py --compare ResNet18 EfficientNetB0 ViT_B16
  python scripts/train.py --set training.epochs=2 --set data.batch_size=32
"""
import argparse
import logging

from pneumonia.config import apply_lung_crop, load_config
from pneumonia.models import ARCHITECTURES
from pneumonia.pipeline import compare_models, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--arch", choices=ARCHITECTURES, help="model to train (default: from the config)")
    parser.add_argument("--compare", nargs="+", choices=ARCHITECTURES, metavar="ARCH",
                        help="train several models with identical settings and compare them")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set training.epochs=2 (repeatable)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = apply_lung_crop(load_config(args.config, args.overrides))

    if args.compare:
        table = compare_models(cfg, args.compare)
        print("\n", table.to_string(float_format=lambda v: f"{v:.4f}"))
    else:
        run_experiment(cfg, args.arch or cfg.model.architecture)


if __name__ == "__main__":
    main()

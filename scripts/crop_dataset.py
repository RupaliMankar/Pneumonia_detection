"""Crop the whole dataset to the lungs, once, before training on cropped images.

Examples:
  python scripts/crop_dataset.py
  python scripts/crop_dataset.py --set preprocessing.margin=0.08
"""
import argparse

import pandas as pd

from pneumonia.config import load_config
from pneumonia.lungcrop import build_cropped_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value (repeatable)")
    args = parser.parse_args()

    log = build_cropped_dataset(load_config(args.config, args.overrides))

    # The % of fallbacks should be similar for NORMAL and PNEUMONIA.
    # If one class falls back much more often, the framing itself reveals the class again.
    print("\nPercentage of images per cropping method:")
    table = pd.crosstab([log["split"], log["class"]], log["method"], normalize="index")
    print((table * 100).round(1).to_string())


if __name__ == "__main__":
    main()

"""Download the Kaggle chest X-ray dataset into data/ (needs a Kaggle API token).

Setup: Kaggle → Settings → "Create New Token", then save the file as
  ~/.kaggle/kaggle.json   (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json)
and install the client:  pip install kaggle
"""
import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DATASET = "paultimothymooney/chest-xray-pneumonia"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data", help="folder to download into (default: data)")
    args = parser.parse_args()

    out = Path(args.out)
    if (out / "chest_xray" / "train").exists():
        print(f"Dataset already extracted in {out / 'chest_xray'}. Nothing to do.")
        return

    out.mkdir(parents=True, exist_ok=True)
    archive = out / "chest-xray-pneumonia.zip"
    if not archive.exists():
        if shutil.which("kaggle") is None:
            sys.exit("The 'kaggle' command was not found. Run: pip install kaggle")
        subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", str(out)], check=True)

    print("Extracting (about 2.3 GB) ...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out)
    print(f"Done: {out / 'chest_xray'}")


if __name__ == "__main__":
    main()

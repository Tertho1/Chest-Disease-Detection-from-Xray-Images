"""Download the four-class chest X-ray dataset from Kaggle.

The dataset is public but Kaggle may still require credentials. Configure
either ``~/.kaggle/kaggle.json`` or the ``KAGGLE_USERNAME`` / ``KAGGLE_KEY``
environment variables before running this script.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import kagglehub

DATASET = "pritpal2873/chest-x-ray-dataset-4-categories"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Destination directory for the raw dataset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {DATASET} ...")
    download_path = Path(kagglehub.dataset_download(DATASET))
    print(f"KaggleHub cache: {download_path}")

    shutil.copytree(download_path, args.dest, dirs_exist_ok=True)
    print(f"Dataset copied to: {args.dest}")

    top_level = sorted(p.name for p in args.dest.iterdir())
    print("Top-level entries:")
    for name in top_level:
        print(f"  - {name}")


if __name__ == "__main__":
    main()

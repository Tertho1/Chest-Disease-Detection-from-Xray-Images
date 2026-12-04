"""Create reproducible train/validation/test splits from the raw dataset.

By default the split is stratified per class at the image level, matching the
original notebook. Use ``--group-aware`` to keep images that share a patient
identifier in the same split. This is strongly recommended for the pneumonia
subset, where filenames such as ``person78_bacteria_378.jpeg`` reveal that one
patient contributes several images.
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(directory: Path) -> list[Path]:
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def resolve_class_root(raw_dir: Path) -> Path:
    """Find the directory whose immediate children are class folders."""
    candidates = [raw_dir, *sorted(p for p in raw_dir.iterdir() if p.is_dir())]
    for candidate in candidates:
        class_dirs = [
            p for p in candidate.iterdir() if p.is_dir() and list_images(p)
        ]
        if len(class_dirs) >= 2:
            return candidate
    raise FileNotFoundError(
        f"Could not find class folders under {raw_dir}. "
        "Pass --raw-dir pointing to the folder that directly contains the classes."
    )


def patient_key(path: Path) -> str:
    """Best-effort patient identifier from a filename.

    The pneumonia subset uses ``person<ID>_...``. Other subsets do not expose a
    patient ID, so each filename is treated as its own group.
    """
    stem = path.stem
    match = re.search(r"person[_-]?(\d+)", stem, flags=re.IGNORECASE)
    if match:
        return f"person{match.group(1)}"
    return stem


def split_items(
    items: list[Path],
    train_ratio: float,
    val_ratio: float,
    rng: random.Random,
    group_aware: bool,
) -> dict[str, list[Path]]:
    if group_aware:
        groups: dict[str, list[Path]] = defaultdict(list)
        for item in items:
            groups[patient_key(item)].append(item)
        keys = sorted(groups)
        rng.shuffle(keys)

        n_groups = len(keys)
        n_train = int(n_groups * train_ratio)
        n_val = int(n_groups * val_ratio)
        train_keys = keys[:n_train]
        val_keys = keys[n_train : n_train + n_val]
        test_keys = keys[n_train + n_val :]

        return {
            "train": [p for key in train_keys for p in groups[key]],
            "val": [p for key in val_keys for p in groups[key]],
            "test": [p for key in test_keys for p in groups[key]],
        }

    shuffled = list(items)
    rng.shuffle(shuffled)
    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "chest_xray_split",
    )
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-aware",
        action="store_true",
        help="Keep images from the same filename-derived patient in one split.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.raw_dir.exists():
        raise FileNotFoundError(f"Raw data not found: {args.raw_dir}")

    test_ratio = 1.0 - args.train - args.val
    if test_ratio <= 0:
        raise ValueError("--train and --val must sum to less than 1.0")

    class_root = resolve_class_root(args.raw_dir)
    print(f"Class root: {class_root}")

    class_dirs = [
        p for p in sorted(class_root.iterdir()) if p.is_dir() and list_images(p)
    ]
    print(f"Classes: {[p.name for p in class_dirs]}")

    # The output is derived data, so regenerate it to keep the split idempotent.
    if args.out_dir.exists():
        print(f"Removing existing split: {args.out_dir}")
        shutil.rmtree(args.out_dir)

    totals = {"train": 0, "val": 0, "test": 0}
    per_class: dict[str, dict[str, int]] = {}

    for class_dir in class_dirs:
        images = list_images(class_dir)
        if not images:
            continue

        rng = random.Random(f"{args.seed}:{class_dir.name}")
        splits = split_items(
            images,
            args.train,
            args.val,
            rng,
            group_aware=args.group_aware,
        )

        per_class[class_dir.name] = {}
        for split_name, files in splits.items():
            destination = args.out_dir / split_name / class_dir.name
            destination.mkdir(parents=True, exist_ok=True)
            for file in files:
                shutil.copy2(file, destination / file.name)
            per_class[class_dir.name][split_name] = len(files)
            totals[split_name] += len(files)

    print("\nSplit counts")
    for class_name, counts in per_class.items():
        print(
            f"  {class_name:<16} "
            f"train={counts['train']:>5}  val={counts['val']:>5}  "
            f"test={counts['test']:>5}"
        )

    print(
        f"\nTotals: train={totals['train']}  val={totals['val']}  "
        f"test={totals['test']}  (grand total={sum(totals.values())})"
    )
    print(f"Output: {args.out_dir}")
    if args.group_aware:
        print("Mode: group-aware (patient IDs derived from filenames)")
    else:
        print("Mode: image-level random split (not leakage-safe)")


if __name__ == "__main__":
    main()

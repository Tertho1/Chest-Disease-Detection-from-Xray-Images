"""Run inference on a single chest radiograph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras

from .config import (
    ARTIFACT_DIR,
    DATA_DIR,
    DEFAULT_MODEL_PATH,
    FOLDER_CLASS_NAMES,
    IMG_SIZE,
    display_name,
)


def load_class_names(data_dir: Path = DATA_DIR) -> list[str]:
    """Resolve class names from training metadata, the split, or defaults."""
    metadata = ARTIFACT_DIR / "class_names.json"
    if metadata.exists():
        return json.loads(metadata.read_text(encoding="utf-8"))

    train_dir = data_dir / "train"
    if train_dir.exists():
        return sorted(p.name for p in train_dir.iterdir() if p.is_dir())

    return list(FOLDER_CLASS_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.exists():
        raise FileNotFoundError(args.image)
    if not args.model.exists():
        raise FileNotFoundError(args.model)

    class_names = load_class_names(args.data_dir)
    model = keras.models.load_model(args.model)
    image = keras.utils.load_img(args.image, target_size=IMG_SIZE)
    array = keras.utils.img_to_array(image)
    array = np.expand_dims(array, axis=0)

    # The model starts with Rescaling(1/255), so pass raw 0-255 values.
    probabilities = model.predict(array, verbose=0)[0]
    order = np.argsort(probabilities)[::-1][: args.top_k]

    print(f"Image: {args.image}")
    for index in order:
        label = class_names[index] if index < len(class_names) else str(index)
        print(f"  {display_name(label):>14}  {probabilities[index]:.4f}")

    top = class_names[int(order[0])] if order[0] < len(class_names) else str(order[0])
    print(f"\nTop prediction: {display_name(top)}")


if __name__ == "__main__":
    main()

"""Dataset loading, augmentation, and class-imbalance utilities."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import BATCH_SIZE, IMG_SIZE, SEED

AUTOTUNE = tf.data.AUTOTUNE
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def count_images(split_dir: str | Path) -> dict[str, int]:
    """Count image files per class directory."""
    split_dir = Path(split_dir)
    counts: dict[str, int] = {}
    if not split_dir.exists():
        return counts
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        counts[class_dir.name] = sum(
            1
            for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
    return counts


def compute_class_weights(split_dir: str | Path) -> dict[int, float]:
    """Balanced class weights in the same order as ``class_names``.

    Weight for class ``i`` is ``n_samples / (n_classes * n_samples_i)``.
    """
    counts = count_images(split_dir)
    if not counts:
        raise FileNotFoundError(f"No class directories found in {split_dir}")

    total = sum(counts.values())
    n_classes = len(counts)
    return {
        index: total / (n_classes * count)
        for index, count in enumerate(counts.values())
        if count > 0
    }


def _augmentation() -> keras.Sequential:
    """Light augmentation applied only to the training split.

    Horizontal flips are included to match the original notebook. They are
    debatable for radiographs because they change laterality; validate their
    effect before using them in a clinical pipeline.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ],
        name="train_augmentation",
    )


def load_datasets(
    data_dir: str | Path,
    *,
    img_size: tuple[int, int] = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
    augment_train: bool = True,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Load train/validation/test splits from ``data_dir``.

    The model itself contains the ``Rescaling(1/255)`` layer, so datasets are
    intentionally left in the 0-255 range.
    """
    data_dir = Path(data_dir)
    common = dict(
        labels="inferred",
        label_mode="int",
        batch_size=batch_size,
        image_size=img_size,
        color_mode="rgb",
    )

    train_ds = keras.utils.image_dataset_from_directory(
        data_dir / "train", shuffle=True, seed=seed, **common
    )
    val_ds = keras.utils.image_dataset_from_directory(
        data_dir / "val", shuffle=False, **common
    )
    test_ds = keras.utils.image_dataset_from_directory(
        data_dir / "test", shuffle=False, **common
    )

    class_names = list(train_ds.class_names)

    if augment_train:
        augmentation = _augmentation()
        train_ds = train_ds.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=AUTOTUNE,
        )

    # Cache validation/test only: caching the augmented training set would
    # freeze one random augmentation for the whole run.
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names

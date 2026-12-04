"""Train the chest X-ray classifier."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .config import (
    ARTIFACT_DIR,
    BATCH_SIZE,
    DATA_DIR,
    DEFAULT_MODEL_PATH,
    EPOCHS,
    IMG_SIZE,
    RESULTS_DIR,
    SEED,
)
from .data import compute_class_weights, load_datasets
from .model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--class-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use balanced class weights (default: enabled).",
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply random flip/rotation/zoom to the training split.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not (args.data_dir / "train").exists():
        raise FileNotFoundError(
            f"Training split not found at {args.data_dir / 'train'}. "
            "Run scripts/download_data.py and scripts/split_data.py first."
        )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, _, class_names = load_datasets(
        args.data_dir,
        img_size=IMG_SIZE,
        batch_size=args.batch_size,
        seed=args.seed,
        augment_train=args.augment,
    )
    print(f"Classes: {class_names}")

    with (ARTIFACT_DIR / "class_names.json").open("w", encoding="utf-8") as fh:
        json.dump(class_names, fh, indent=2)

    class_weights = None
    if args.class_weights:
        class_weights = compute_class_weights(args.data_dir / "train")
        print(f"Class weights: {class_weights}")

    model = build_model(num_classes=len(class_names), img_size=IMG_SIZE)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(args.output),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(RESULTS_DIR / "training_log.csv")),
        keras.callbacks.TerminateOnNaN(),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    model.save(args.output)
    history_path = RESULTS_DIR / "history.json"
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {key: [float(v) for v in values] for key, values in history.history.items()},
            fh,
            indent=2,
        )

    val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
    print(f"\nBest model: {args.output}")
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"History: {history_path}")


if __name__ == "__main__":
    main()

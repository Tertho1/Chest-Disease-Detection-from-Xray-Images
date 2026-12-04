"""Evaluate a trained model on the validation or test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from tensorflow import keras

from .config import (
    BATCH_SIZE,
    DATA_DIR,
    DEFAULT_MODEL_PATH,
    IMG_SIZE,
    RESULTS_DIR,
    display_name,
)

AUTOTUNE = tf.data.AUTOTUNE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_dir = args.data_dir / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split not found: {split_dir}")
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    ds = keras.utils.image_dataset_from_directory(
        split_dir,
        labels="inferred",
        label_mode="int",
        batch_size=args.batch_size,
        image_size=IMG_SIZE,
        color_mode="rgb",
        shuffle=False,
    )
    class_names = list(ds.class_names)
    ds = ds.cache().prefetch(AUTOTUNE)

    model = keras.models.load_model(args.model)
    probs = model.predict(ds, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    y_true = np.concatenate([labels.numpy() for _, labels in ds], axis=0)

    labels = list(range(len(class_names)))
    target_names = [display_name(name) for name in class_names]
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
        digits=4,
    )
    print(report)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    metrics: dict[str, object] = {
        "split": args.split,
        "model": str(args.model),
        "n_samples": int(len(y_true)),
        "class_names": class_names,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro": {
            "precision": float(macro[0]),
            "recall": float(macro[1]),
            "f1": float(macro[2]),
        },
        "weighted": {
            "precision": float(weighted[0]),
            "recall": float(weighted[1]),
            "f1": float(weighted[2]),
        },
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        },
    }

    try:
        y_one_hot = np.eye(len(class_names))[y_true]
        metrics["macro_auroc_ovr"] = float(
            roc_auc_score(y_one_hot, probs, average="macro", multi_class="ovr")
        )
    except ValueError as exc:
        metrics["macro_auroc_ovr"] = None
        metrics["auroc_error"] = str(exc)

    with (args.output_dir / "classification_report.txt").open("w", encoding="utf-8") as fh:
        fh.write(report)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(f"Confusion matrix — {args.split} split")
    plt.tight_layout()
    plt.savefig(args.output_dir / "confusion_matrix.png", dpi=180)
    plt.close()

    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro']['f1']:.4f}")
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()

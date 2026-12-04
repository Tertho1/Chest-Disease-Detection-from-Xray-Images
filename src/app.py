"""Gradio demo for the chest X-ray classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf
from tensorflow import keras

from .config import DATA_DIR, DEFAULT_MODEL_PATH, IMG_SIZE, display_name
from .predict import load_class_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = load_class_names(args.data_dir)
    model = keras.models.load_model(args.model)

    def predict(image: np.ndarray | None) -> dict[str, float]:
        if image is None:
            return {}

        array = np.asarray(image)
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        if array.shape[-1] == 4:
            array = array[..., :3]

        # Gradio may hand back uint8 or float 0-1; the model expects 0-255.
        if array.dtype != np.uint8:
            if array.max() <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)

        array = tf.image.resize(array, IMG_SIZE).numpy().astype(np.uint8)
        probabilities = model.predict(np.expand_dims(array, axis=0), verbose=0)[0]
        order = np.argsort(probabilities)[::-1][:3]

        return {
            display_name(class_names[i]): float(probabilities[i])
            for i in order
        }

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="numpy", label="Chest X-ray"),
        outputs=gr.Label(num_top_classes=3, label="Predictions"),
        title="Chest X-ray Disease Classifier",
        description=(
            "Research prototype for four-class classification: COVID-19, "
            "pneumonia, tuberculosis, and normal. Not for clinical use."
        ),
        examples=None,
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()

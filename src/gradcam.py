"""Grad-CAM visualisation for the chest X-ray classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from .config import DEFAULT_MODEL_PATH, IMG_SIZE


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: keras.Model,
    last_conv_layer_name: str = "conv_3",
) -> np.ndarray:
    """Return a normalised Grad-CAM heatmap for the top predicted class.

    ``img_array`` must be a batch of raw 0-255 images, matching the model's
    built-in Rescaling layer.
    """
    grad_model = keras.Model(
        model.inputs,
        [model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def save_gradcam(
    image_path: str | Path,
    heatmap: np.ndarray,
    output_path: str | Path,
    alpha: float = 0.4,
) -> None:
    """Overlay a Grad-CAM heatmap on the original image and save it."""
    image = keras.utils.load_img(image_path)
    image = image.resize((heatmap.shape[1], heatmap.shape[0]))
    image_array = keras.utils.img_to_array(image).astype("float32") / 255.0

    colormap = plt.cm.jet(heatmap)[..., :3]
    overlay = image_array * (1.0 - alpha) + colormap * alpha
    plt.imsave(output_path, np.clip(overlay, 0, 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=Path("results/gradcam.png"))
    parser.add_argument("--layer", default="conv_3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = keras.models.load_model(args.model)
    image = keras.utils.load_img(args.image, target_size=IMG_SIZE)
    array = keras.utils.img_to_array(image)
    batch = np.expand_dims(array, axis=0)

    probabilities = model.predict(batch, verbose=0)[0]
    predicted = int(np.argmax(probabilities))
    heatmap = make_gradcam_heatmap(batch, model, args.layer)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_gradcam(args.image, heatmap, args.output)
    print(f"Predicted class index: {predicted} ({probabilities[predicted]:.4f})")
    print(f"Grad-CAM saved to: {args.output}")


if __name__ == "__main__":
    main()

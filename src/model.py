"""CNN architecture used in the baseline and cleaned pipeline."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

from .config import IMG_SIZE


def build_model(
    num_classes: int = 4,
    img_size: tuple[int, int] = IMG_SIZE,
    dropout: float = 0.5,
) -> keras.Model:
    """Build the 3-block CNN from the original assignment.

    A ``Rescaling`` layer is placed first so that raw 0-255 images are
    normalised identically during training, evaluation, and serving. The
    original notebook omitted this layer and then normalised by 255 in the
    demo, which caused a train/serve mismatch.
    """
    inputs = keras.Input(shape=(*img_size, 3), name="chest_xray")
    x = layers.Rescaling(1.0 / 255.0, name="rescaling")(inputs)

    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv_1")(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.MaxPooling2D(3, padding="same", name="pool_1")(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="conv_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.MaxPooling2D(3, padding="same", name="pool_2")(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="conv_3")(x)
    x = layers.BatchNormalization(name="bn_3")(x)
    x = layers.MaxPooling2D(3, padding="same", name="pool_3")(x)

    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation="relu", name="dense_1")(x)
    x = layers.Dropout(dropout, name="dropout_1")(x)
    x = layers.Dense(64, activation="relu", name="dense_2")(x)
    x = layers.Dropout(dropout, name="dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs, outputs, name="chest_xray_cnn")

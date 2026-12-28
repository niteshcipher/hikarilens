"""Model builders for MobileNetV2, EfficientNetB0, and Custom CNN.

All architectures accept float32 RGB inputs in range [0, 255] and apply their
own normalization internally using built-in Keras layers (no Lambda layers),
ensuring clean serialization and consistent inference across API, UI, and CLI.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models

from .config import IMG_SIZE, NUM_CLASSES


SUPPORTED_ARCHITECTURES = ("mobilenetv2", "efficientnetb0", "custom_cnn")


def build_optimizer(name: str, learning_rate: float) -> tf.keras.optimizers.Optimizer:
    name_l = name.lower()
    if name_l == "adam":
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    if name_l == "adamw":
        return tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4)
    if name_l == "rmsprop":
        return tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    if name_l == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9, nesterov=True)
    raise ValueError(f"Unsupported optimizer '{name}'. Choose from adam, adamw, rmsprop, sgd.")


def build_mobilenetv2(
    input_shape: tuple[int, int, int] = (*IMG_SIZE, 3),
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.3,
    dense_units: int = 128,
    weights: str | None = "imagenet",
    trainable_backbone: bool = False,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    inputs = layers.Input(shape=input_shape, name="image_input")
    # MobileNetV2 expects [-1, 1]
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(inputs)
    backbone = tf.keras.applications.MobileNetV2(
        weights=weights,
        include_top=False,
        input_shape=input_shape,
    )
    backbone.trainable = trainable_backbone
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    x = layers.Dense(dense_units, activation="relu", name="head_dense")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="head_dropout2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = models.Model(inputs=inputs, outputs=outputs, name="hikarilens_mobilenetv2")
    return model, backbone


def build_efficientnetb0(
    input_shape: tuple[int, int, int] = (*IMG_SIZE, 3),
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.35,
    dense_units: int = 128,
    weights: str | None = "imagenet",
    trainable_backbone: bool = False,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    inputs = layers.Input(shape=input_shape, name="image_input")
    # EfficientNetB0 includes built-in rescaling & normalization expecting [0, 255]
    backbone = tf.keras.applications.EfficientNetB0(
        weights=weights,
        include_top=False,
        input_shape=input_shape,
    )
    backbone.trainable = trainable_backbone
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    x = layers.Dense(dense_units, activation="relu", name="head_dense")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="head_dropout2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = models.Model(inputs=inputs, outputs=outputs, name="hikarilens_efficientnetb0")
    return model, backbone


def build_custom_cnn(
    input_shape: tuple[int, int, int] = (*IMG_SIZE, 3),
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.35,
    dense_units: int = 128,
) -> tuple[tf.keras.Model, None]:
    inputs = layers.Input(shape=input_shape, name="image_input")
    x = layers.Rescaling(scale=1.0 / 255.0, name="cnn_rescale")(inputs)

    for block_idx, filters in enumerate((32, 64, 128, 256), start=1):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{block_idx}_a")(x)
        x = layers.BatchNormalization(name=f"bn{block_idx}_a")(x)
        x = layers.Activation("relu", name=f"relu{block_idx}_a")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{block_idx}_b")(x)
        x = layers.BatchNormalization(name=f"bn{block_idx}_b")(x)
        x = layers.Activation("relu", name=f"relu{block_idx}_b")(x)
        x = layers.MaxPooling2D(2, name=f"pool{block_idx}")(x)
        if block_idx >= 3:
            x = layers.Dropout(0.15, name=f"drop{block_idx}")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    x = layers.Dense(dense_units, activation="relu", name="head_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = models.Model(inputs=inputs, outputs=outputs, name="hikarilens_custom_cnn")
    return model, None


def build_model(
    architecture: str,
    input_shape: tuple[int, int, int] = (*IMG_SIZE, 3),
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = 0.3,
    dense_units: int = 128,
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model | None]:
    arch = architecture.lower()
    if arch == "mobilenetv2":
        return build_mobilenetv2(input_shape, num_classes, dropout_rate, dense_units, weights=weights)
    if arch == "efficientnetb0":
        return build_efficientnetb0(input_shape, num_classes, dropout_rate, dense_units, weights=weights)
    if arch == "custom_cnn":
        return build_custom_cnn(input_shape, num_classes, dropout_rate, dense_units)
    raise ValueError(f"Unsupported architecture '{architecture}'. Choose from {SUPPORTED_ARCHITECTURES}.")

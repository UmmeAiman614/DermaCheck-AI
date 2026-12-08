"""MobileNetV2 transfer-learning architecture (Keras).

The same builder is used for training, evaluation and the Streamlit app so the
label order and input contract cannot drift between them.
"""

from __future__ import annotations

from typing import Optional, Tuple

from config import config


def build_model(
    num_classes: int = config.NUM_CLASSES,
    input_shape: Tuple[int, int, int] = (*config.IMG_SIZE, 3),
    dropout: float = config.TRAIN_CONFIG.dropout,
    dense_units: int = 0,
    weights: Optional[str] = "imagenet",
    trainable_base: bool = False,
):
    """Create the MobileNetV2 classifier.

    Parameters
    ----------
    weights:
        ``"imagenet"`` for real training; ``None`` for offline unit tests.
    trainable_base:
        Stage 1 keeps the base frozen.  Stage 2 calls
        :func:`configure_fine_tuning`.
    """

    from tensorflow.keras import Model, layers
    from tensorflow.keras.applications import MobileNetV2

    base = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base.trainable = bool(trainable_base)

    inputs = layers.Input(shape=input_shape, name="dermatoscopic_image")
    # ``training=False`` keeps BatchNormalization in inference mode even when
    # the rest of the network is fine-tuned (recommended for small datasets).
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    if dense_units and dense_units > 0:
        x = layers.Dense(dense_units, activation="relu", name="dense_features")(x)
        x = layers.Dropout(dropout, name="dropout_features")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="predictions",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="dermacheck_mobilenetv2")
    return model


def configure_fine_tuning(model, unfreeze_last_n_layers: int = 30) -> int:
    """Unfreeze the top ``n`` base layers, keeping BatchNorm layers frozen.

    Returns the number of trainable layers in the base model.
    """

    from tensorflow.keras import layers

    base = None
    for layer in model.layers:
        if layer.name.startswith("mobilenetv2"):
            base = layer
            break
    if base is None:
        raise ValueError("MobileNetV2 base layer not found in the model")

    base.trainable = True
    cutoff = max(0, len(base.layers) - int(unfreeze_last_n_layers))
    trainable = 0
    for index, layer in enumerate(base.layers):
        layer.trainable = index >= cutoff and not isinstance(
            layer, layers.BatchNormalization
        )
        if layer.trainable:
            trainable += 1
    return trainable


def compile_model(model, learning_rate: float, label_smoothing: float = 0.0):
    """Compile with categorical cross-entropy and macro-F1 monitoring."""

    from tensorflow.keras import losses, optimizers

    from src.model.keras_metrics import MacroF1

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=[
            "accuracy",
            MacroF1(num_classes=model.output_shape[-1]),
        ],
    )
    return model


def set_global_seed(seed: int = config.RANDOM_SEED) -> None:
    """Best-effort reproducibility for Python, NumPy and TensorFlow."""

    import os
    import random

    import numpy as np
    import tensorflow as tf

    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

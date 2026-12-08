"""Training-only image augmentation.

Augmentation is applied to the training pipeline only.  Validation and test
images are never flipped, rotated, brightened or resampled.

Vertical flipping is enabled because dermatoscopic images have no canonical
up direction; the team verified visually that vertical flips keep lesions
plausible (see docs/methodology.md).
"""

from __future__ import annotations

from typing import Tuple


def build_augmentation(seed: int | None = None):
    """Return a Keras augmentation block for training batches."""

    import tensorflow as tf
    from tensorflow.keras import layers

    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomFlip("vertical", seed=seed),
            layers.RandomRotation(0.05, fill_mode="reflect", seed=seed),
            layers.RandomBrightness(0.08, value_range=(-1.0, 1.0), seed=seed),
        ],
        name="training_augmentation",
    )


def augmentation_summary() -> Tuple[str, ...]:
    """Human-readable description used in the report and UI."""

    return (
        "Random horizontal flip",
        "Random vertical flip",
        "Small rotation (±~18°)",
        "Brightness adjustment (±0.08 in the [-1, 1] range)",
    )

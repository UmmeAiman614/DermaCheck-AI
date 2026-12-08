"""Keras metrics used for training and checkpoint monitoring.

``MacroF1`` is registered as a serializable Keras object so saved models can be
reloaded without custom-object surprises.
"""

from __future__ import annotations

import tensorflow as tf

from config import config


@tf.keras.utils.register_keras_serializable(package="DermaCheck")
class MacroF1(tf.keras.metrics.Metric):
    """Macro-averaged F1 over the seven classes, accumulated per epoch."""

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        name: str = "macro_f1",
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.num_classes = int(num_classes)
        self.confusion = self.add_weight(
            name="confusion",
            shape=(self.num_classes, self.num_classes),
            initializer="zeros",
            dtype=tf.float32,
        )

    def update_state(self, y_true, y_pred, sample_weight=None) -> None:
        y_true = tf.argmax(y_true, axis=-1)
        y_pred = tf.argmax(y_pred, axis=-1)
        matrix = tf.math.confusion_matrix(
            y_true,
            y_pred,
            num_classes=self.num_classes,
            dtype=tf.float32,
        )
        self.confusion.assign_add(matrix)

    def result(self):
        matrix = tf.cast(self.confusion, tf.float32)
        true_positive = tf.linalg.diag_part(matrix)
        false_positive = tf.reduce_sum(matrix, axis=0) - true_positive
        false_negative = tf.reduce_sum(matrix, axis=1) - true_positive
        f1 = 2 * true_positive / (
            2 * true_positive + false_positive + false_negative + 1e-7
        )
        return tf.reduce_mean(f1)

    def reset_state(self) -> None:
        self.confusion.assign(tf.zeros_like(self.confusion))

    def get_config(self) -> dict:
        config_dict = super().get_config()
        config_dict.update({"num_classes": self.num_classes})
        return config_dict


def macro_f1_from_confusion(matrix) -> float:
    """NumPy macro-F1 for a confusion matrix (used in reporting/tests)."""

    import numpy as np

    matrix = np.asarray(matrix, dtype=float)
    true_positive = np.diag(matrix)
    false_positive = matrix.sum(axis=0) - true_positive
    false_negative = matrix.sum(axis=1) - true_positive
    f1 = 2 * true_positive / (
        2 * true_positive + false_positive + false_negative + 1e-12
    )
    return float(np.mean(f1))

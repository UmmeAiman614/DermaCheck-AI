"""Tests for the MobileNetV2 architecture, metric and save/load contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from config import config  # noqa: E402
from src.model.architecture import (  # noqa: E402
    build_model,
    compile_model,
    configure_fine_tuning,
)
from src.model.keras_metrics import MacroF1  # noqa: E402


@pytest.fixture(scope="module")
def untrained_model():
    return build_model(weights=None, dropout=0.2)


def test_model_output_shape_and_softmax(untrained_model) -> None:
    assert untrained_model.output_shape == (None, config.NUM_CLASSES)
    batch = np.zeros((2, 224, 224, 3), dtype=np.float32)
    probabilities = untrained_model.predict(batch, verbose=0)
    assert probabilities.shape == (2, 7)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert (probabilities >= 0).all()


def test_fine_tuning_freezes_batch_norm(untrained_model) -> None:
    trainable = configure_fine_tuning(untrained_model, unfreeze_last_n_layers=20)
    assert trainable > 0
    base = next(
        layer for layer in untrained_model.layers if layer.name.startswith("mobilenetv2")
    )
    batch_norm_layers = [
        layer for layer in base.layers if isinstance(layer, tf.keras.layers.BatchNormalization)
    ]
    assert batch_norm_layers
    assert all(not layer.trainable for layer in batch_norm_layers)


def test_macro_f1_metric_perfect_predictions() -> None:
    metric = MacroF1(num_classes=7)
    labels = np.eye(7, dtype=np.float32)
    metric.update_state(labels, labels)
    assert np.isclose(float(metric.result()), 1.0, atol=1e-5)
    metric.reset_state()
    assert np.isclose(float(metric.result()), 0.0, atol=1e-6)


def test_compile_and_single_training_step(untrained_model) -> None:
    compile_model(untrained_model, learning_rate=1e-3)
    images = np.random.default_rng(0).uniform(-1, 1, size=(4, 224, 224, 3)).astype(
        np.float32
    )
    labels = tf.one_hot([0, 1, 2, 3], config.NUM_CLASSES)
    history = untrained_model.fit(images, labels, epochs=1, batch_size=4, verbose=0)
    assert "loss" in history.history
    assert "macro_f1" in history.history


def test_model_round_trip_save_load(tmp_path: Path) -> None:
    from tensorflow.keras.models import load_model

    model = build_model(weights=None, dropout=0.1, dense_units=0)
    path = tmp_path / "model.keras"
    model.save(path)
    assert path.exists() and path.stat().st_size > 0
    restored = load_model(
        path, compile=False, custom_objects={"MacroF1": MacroF1}
    )
    sample = np.zeros((1, 224, 224, 3), dtype=np.float32)
    assert restored.predict(sample, verbose=0).shape == (1, 7)

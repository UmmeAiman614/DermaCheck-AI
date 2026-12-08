"""Tests for metadata cleaning, image loading and preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from config import config
from src.data.metadata import (
    attach_image_paths,
    class_distribution,
    clean_metadata,
    dataset_summary,
)
from src.data.preprocessing import (
    compute_class_weights,
    load_image,
    preprocess_image_array,
)
from tests.conftest import image_bytes


def test_clean_metadata_maps_labels_and_reports_issues() -> None:
    frame = pd.DataFrame(
        {
            "image_id": ["ISIC_1", "ISIC_2", "ISIC_2", "ISIC_3", "ISIC_4"],
            "lesion_id": ["HAM_1", None, "HAM_2", "HAM_3", "HAM_1"],
            "dx": ["nv", "mel", "mel", "bcc", "unknown_code"],
            "age": [50, 60, 60, 70, 20],
            "sex": ["male", "female", "female", "male", "female"],
            "localization": ["back"] * 5,
        }
    )
    cleaned, issues = clean_metadata(frame)
    assert len(cleaned) == 3
    assert issues["duplicate_image_ids"] == 1
    assert issues["unknown_diagnosis"] == 1
    assert issues["missing_lesion_id"] == 1
    assert set(cleaned["label"]).issubset(set(config.LABEL_ORDER))
    assert cleaned.loc[cleaned["image_id"] == "ISIC_2", "lesion_id"].iloc[0].startswith(
        "NO_LESION_ID_"
    )


def test_class_distribution_reindexes_all_seven_classes(
    synthetic_metadata: pd.DataFrame,
) -> None:
    distribution = class_distribution(synthetic_metadata)
    assert list(distribution["label"]) == list(config.LABEL_ORDER)
    assert distribution["images"].sum() == len(synthetic_metadata)
    assert np.isclose(distribution["percentage"].sum(), 100.0, atol=0.2)


def test_attach_image_paths_and_summary(
    synthetic_metadata: pd.DataFrame, synthetic_images: Path
) -> None:
    attached = attach_image_paths(synthetic_metadata, synthetic_images)
    assert attached["file_exists"].all()
    summary = dataset_summary(attached)
    assert summary["images"] == len(attached)
    assert summary["classes"] == 7


def test_load_image_resizes_and_converts_to_rgb(tmp_path: Path) -> None:
    path = tmp_path / "sample.png"
    Image.new("RGBA", (400, 300), (120, 60, 40, 255)).save(path)
    array = load_image(path)
    assert array.shape == (224, 224, 3)
    assert array.dtype == np.uint8


def test_preprocess_range_matches_mobilenetv2() -> None:
    white = np.full((224, 224, 3), 255, dtype=np.uint8)
    black = np.zeros((224, 224, 3), dtype=np.uint8)
    assert np.allclose(preprocess_image_array(white), 1.0)
    assert np.allclose(preprocess_image_array(black), -1.0)
    with pytest.raises(ValueError):
        preprocess_image_array(np.zeros((224, 224), dtype=np.uint8))


def test_compute_class_weights_are_balanced() -> None:
    labels = [0] * 10 + [1] * 5 + [2] * 1
    weights = compute_class_weights(labels)
    assert set(weights) == {0, 1, 2}
    assert weights[2] > weights[1] > weights[0]
    # sklearn's balanced formula: n_samples / (n_classes * count)
    assert np.isclose(weights[0], 16 / (3 * 10))


def test_load_image_rejects_non_image(tmp_path: Path) -> None:
    path = tmp_path / "bad.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(Exception):
        load_image(path)


def test_synthetic_image_bytes_are_decodable() -> None:
    from io import BytesIO

    with Image.open(BytesIO(image_bytes())) as image:
        assert image.size == (320, 240)

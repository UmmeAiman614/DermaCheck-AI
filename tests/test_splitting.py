"""Tests for the grouped, stratified two-stage split and leakage assertion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import config
from src.data.splitting import (
    assert_complete_assignment,
    assert_no_lesion_overlap,
    assign_splits,
    split_statistics,
)


def test_two_stage_split_is_lesion_disjoint(synthetic_metadata: pd.DataFrame) -> None:
    assigned = assign_splits(synthetic_metadata, seed=42)
    assert set(assigned["split"]) == {"train", "val", "test"}
    assert assigned["image_id"].is_unique
    assert assigned["split"].notna().all()
    assert_no_lesion_overlap(assigned)

    stats = split_statistics(assigned)
    assert stats["verification"]["lesion_overlap"] == 0
    assert stats["verification"]["images_assigned_once"] is True
    total = sum(stats["partitions"][name]["images"] for name in config.SPLIT_NAMES)
    assert total == len(synthetic_metadata)


def test_split_is_reproducible(synthetic_metadata: pd.DataFrame) -> None:
    first = assign_splits(synthetic_metadata, seed=42)
    second = assign_splits(synthetic_metadata, seed=42)
    pd.testing.assert_series_equal(
        first.sort_values("image_id")["split"].reset_index(drop=True),
        second.sort_values("image_id")["split"].reset_index(drop=True),
    )


def test_split_preserves_rare_classes(synthetic_metadata: pd.DataFrame) -> None:
    assigned = assign_splits(synthetic_metadata, seed=42)
    stats = split_statistics(assigned)
    for split_name in config.SPLIT_NAMES:
        for code in config.LABEL_ORDER:
            assert stats["partitions"][split_name]["per_class"][code] > 0, (
                f"{code} missing from {split_name}"
            )


def test_overlap_assertion_raises_on_leakage(synthetic_metadata: pd.DataFrame) -> None:
    assigned = assign_splits(synthetic_metadata, seed=42)
    lesion = assigned["lesion_id"].iloc[0]
    indices = assigned.index[assigned["lesion_id"] == lesion]
    # Force a leak: move one image of the lesion into another split.
    current = assigned.loc[indices[0], "split"]
    assigned.loc[indices[0], "split"] = "test" if current != "test" else "train"
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_lesion_overlap(assigned)


def test_complete_assignment_detects_duplicate_rows(
    synthetic_metadata: pd.DataFrame,
) -> None:
    frame = synthetic_metadata.copy()
    frame["split"] = "train"
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(AssertionError):
        assert_complete_assignment(duplicated, len(frame))


def test_split_statistics_tracks_lesions(synthetic_metadata: pd.DataFrame) -> None:
    assigned = assign_splits(synthetic_metadata, seed=42)
    stats = split_statistics(assigned)
    lesion_total = sum(
        stats["partitions"][name]["lesions"] for name in config.SPLIT_NAMES
    )
    assert lesion_total == assigned["lesion_id"].nunique()
    assert stats["total_images"] == len(assigned)

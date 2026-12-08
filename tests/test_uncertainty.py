"""Tests for threshold selection, uncertainty status and threshold persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from config import config
from src.model.uncertainty import (
    DEFAULT_TAU,
    apply_uncertainty,
    coverage_error_curve,
    load_threshold,
    save_threshold,
    select_threshold,
    validation_uncertainty_summary,
)


def test_coverage_error_curve_basic() -> None:
    scores = [0.9, 0.8, 0.6, 0.55, 0.4]
    correct = [True, True, False, True, False]
    curve = coverage_error_curve(scores, correct)
    at_half = next(row for row in curve if row["threshold"] == 0.4)
    assert at_half["coverage"] == pytest.approx(1.0)
    assert at_half["error"] == pytest.approx(0.4)


def test_select_threshold_respects_pre_registered_window() -> None:
    scores = [0.95, 0.9, 0.85, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4]
    correct = [True, True, True, True, True, True, True, False, False, False]
    result = select_threshold(scores, correct, min_coverage=0.7, max_error=0.15)
    assert result["constraint_met"] is True
    assert result["coverage"] >= 0.7
    assert result["error"] <= 0.15
    assert 0.0 <= result["tau"] <= 1.0


def test_select_threshold_records_infeasible_window() -> None:
    scores = [0.9, 0.8, 0.7, 0.6]
    correct = [False, False, True, False]
    result = select_threshold(scores, correct, min_coverage=0.95, max_error=0.01)
    assert result["constraint_met"] is False
    assert "tau" in result


def test_apply_uncertainty_flags_low_confidence() -> None:
    probabilities = [0.10, 0.05, 0.05, 0.05, 0.60, 0.10, 0.05]
    result = apply_uncertainty(probabilities, tau=0.65)
    assert result["is_uncertain"] is True
    assert result["label"] == "MEL"
    assert len(result["top3"]) == 3


def test_apply_uncertainty_confident_prediction() -> None:
    probabilities = [0.02, 0.03, 0.03, 0.02, 0.80, 0.06, 0.04]
    result = apply_uncertainty(probabilities, tau=0.5)
    assert result["is_uncertain"] is False
    assert result["label"] == "MEL"
    assert result["top3"][0]["score"] == pytest.approx(0.80)


def test_apply_uncertainty_validates_score_count() -> None:
    with pytest.raises(ValueError):
        apply_uncertainty([0.5, 0.5], tau=0.4)


def test_validation_uncertainty_summary() -> None:
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.4, 0.35, 0.25],
            [0.36, 0.34, 0.30],
        ]
    )
    probabilities = np.pad(probabilities, ((0, 0), (0, 4)))
    summary = validation_uncertainty_summary(probabilities, [0, 0, 1], tau=0.5)
    assert summary["uncertain_count"] == 2
    assert summary["coverage"] == pytest.approx(1 / 3)
    assert summary["error_among_covered"] == 0.0


def test_threshold_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "tau.json"
    payload = {"tau": 0.62, "coverage": 0.88, "error": 0.1}
    save_threshold(payload, path)
    tau, source = load_threshold(path)
    assert tau == pytest.approx(0.62)
    assert source == "validated"
    assert json.loads(path.read_text())["tau"] == pytest.approx(0.62)


def test_default_threshold_when_file_missing(tmp_path: Path) -> None:
    tau, source = load_threshold(tmp_path / "missing.json")
    assert tau == DEFAULT_TAU
    assert source == "default"


def test_config_pre_registered_window_is_sane() -> None:
    assert 0 < config.UNCERTAINTY_CONFIG.min_coverage < 1
    assert 0 < config.UNCERTAINTY_CONFIG.max_error < 1

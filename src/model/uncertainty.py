"""Uncertainty handling with a pre-registered threshold selection rule.

Softmax outputs are treated as **model scores**, not calibrated medical
probabilities.  The threshold τ is selected on the validation partition only,
using the coverage/error constraints fixed in ``config.UncertaintyConfig``
before any tuning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import config
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.uncertainty")

# Used only when no validation-selected threshold file exists.  The UI labels
# this clearly as an untuned default; it is never presented as a tuned value.
DEFAULT_TAU: float = 0.50


def coverage_error_curve(
    scores: Sequence[float],
    correct: Sequence[bool],
    thresholds: Optional[Sequence[float]] = None,
) -> List[Dict[str, float]]:
    """Return coverage and error for each candidate threshold.

    A prediction is "covered" when its top score is >= threshold.  Error is the
    error rate **among covered predictions** (selective error).
    """

    scores_array = np.asarray(scores, dtype=float)
    correct_array = np.asarray(correct, dtype=bool)
    if len(scores_array) != len(correct_array):
        raise ValueError("scores and correct must have equal length")
    if thresholds is None:
        thresholds = np.round(np.unique(scores_array), 4)
    rows: List[Dict[str, float]] = []
    for threshold in thresholds:
        covered = scores_array >= threshold
        coverage = float(covered.mean()) if len(scores_array) else 0.0
        if covered.any():
            error = float(1.0 - correct_array[covered].mean())
        else:
            error = 0.0
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": coverage,
                "error": error,
                "n_covered": int(covered.sum()),
            }
        )
    return rows


def select_threshold(
    scores: Sequence[float],
    correct: Sequence[bool],
    min_coverage: float = config.UNCERTAINTY_CONFIG.min_coverage,
    max_error: float = config.UNCERTAINTY_CONFIG.max_error,
) -> Dict[str, object]:
    """Select τ using the pre-registered rule.

    1. Keep candidates with coverage >= min_coverage and error <= max_error.
    2. Pick the highest eligible threshold, breaking ties by higher coverage.
    3. If the window is infeasible, pick the candidate with coverage >=
       min_coverage that minimises error and record ``constraint_met=False``.
    """

    curve = coverage_error_curve(scores, correct)
    if not curve:
        raise ValueError("Cannot select a threshold from empty data")

    eligible = [
        row
        for row in curve
        if row["coverage"] >= min_coverage and row["error"] <= max_error
    ]
    constraint_met = bool(eligible)
    if eligible:
        chosen = sorted(
            eligible, key=lambda row: (row["threshold"], row["coverage"]), reverse=True
        )[0]
    else:
        feasible = [row for row in curve if row["coverage"] >= min_coverage]
        pool = feasible or curve
        chosen = sorted(pool, key=lambda row: (row["error"], -row["coverage"]))[0]
        LOGGER.warning(
            "Pre-registered uncertainty window (coverage>=%.2f, error<=%.2f) "
            "was not feasible; recording the closest threshold %.4f.",
            min_coverage,
            max_error,
            chosen["threshold"],
        )

    return {
        "tau": float(chosen["threshold"]),
        "coverage": float(chosen["coverage"]),
        "error": float(chosen["error"]),
        "n_covered": int(chosen["n_covered"]),
        "n_total": int(len(scores)),
        "constraint_met": constraint_met,
        "min_coverage_target": float(min_coverage),
        "max_error_target": float(max_error),
        "selection_rule": (
            "highest threshold with coverage>=min_coverage and error<=max_error; "
            "fallback: lowest error among coverage>=min_coverage"
        ),
    }


def save_threshold(result: Dict[str, object], path: Path = config.UNCERTAINTY_CONFIG_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return path


def load_threshold(
    path: Path = config.UNCERTAINTY_CONFIG_PATH,
) -> Tuple[float, str]:
    """Return ``(tau, source)`` where source is ``validated`` or ``default``."""

    path = Path(path)
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "tau" in payload:
            return float(payload["tau"]), "validated"
    return DEFAULT_TAU, "default"


def apply_uncertainty(
    probabilities: Sequence[float], tau: float
) -> Dict[str, object]:
    """Return top-1/top-3 predictions and the uncertainty decision."""

    probabilities = np.asarray(probabilities, dtype=float).ravel()
    if probabilities.size != config.NUM_CLASSES:
        raise ValueError(
            f"Expected {config.NUM_CLASSES} class scores, got {probabilities.size}"
        )
    order = np.argsort(probabilities)[::-1]
    top1 = int(order[0])
    top3 = [
        {
            "label": config.LABEL_ORDER[int(index)],
            "name": config.LABEL_INFO[config.LABEL_ORDER[int(index)]]["name"],
            "score": float(probabilities[int(index)]),
        }
        for index in order[:3]
    ]
    score = float(probabilities[top1])
    return {
        "label": config.LABEL_ORDER[top1],
        "label_index": top1,
        "name": config.LABEL_INFO[config.LABEL_ORDER[top1]]["name"],
        "score": score,
        "top3": top3,
        "tau": float(tau),
        "is_uncertain": bool(score < float(tau)),
    }


def validation_uncertainty_summary(
    probabilities: np.ndarray, true_labels: Sequence[int], tau: float
) -> Dict[str, object]:
    """Report uncertain frequency and selective accuracy on a partition."""

    probabilities = np.asarray(probabilities)
    true_labels = np.asarray(true_labels)
    top_scores = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    uncertain = top_scores < tau
    covered = ~uncertain
    covered_accuracy = (
        float((predictions[covered] == true_labels[covered]).mean())
        if covered.any()
        else 0.0
    )
    return {
        "tau": float(tau),
        "n": int(len(true_labels)),
        "uncertain_count": int(uncertain.sum()),
        "uncertain_fraction": float(uncertain.mean()) if len(true_labels) else 0.0,
        "coverage": float(covered.mean()) if len(true_labels) else 0.0,
        "error_among_covered": float(1.0 - covered_accuracy) if covered.any() else 0.0,
        "accuracy_all": float((predictions == true_labels).mean())
        if len(true_labels)
        else 0.0,
    }

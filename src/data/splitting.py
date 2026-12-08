"""Lesion-grouped, stratified, two-stage train/validation/test splitting.

Design (pre-registered, see docs/methodology.md):

Stage 1 — ``StratifiedGroupKFold(n_splits=7)`` over all images, groups =
``lesion_id``.  Fold 0 becomes the held-out **test** partition (~1/7 = 14%).

Stage 2 — ``StratifiedGroupKFold(n_splits=6)`` over the remaining images, with
the same grouping.  Fold 0 becomes **validation** (~1/6 of the remainder =
14% of all images).  The rest is **training** (~72%).

The split is asserted to be lesion-disjoint.  Patient identifiers are not
available in HAM10000, so patient-level leakage cannot be excluded; this is
documented as a limitation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import config
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.splitting")


def assert_no_lesion_overlap(frame: pd.DataFrame) -> None:
    """Raise AssertionError if any lesion_id occurs in more than one split.

    This is a hard safety check: overlap would leak images of the same lesion
    between training and evaluation.
    """

    if not {"lesion_id", "split"}.issubset(frame.columns):
        raise AssertionError("Frame must contain lesion_id and split columns")

    overlaps = (
        frame.groupby("lesion_id")["split"].nunique().loc[lambda s: s > 1]
    )
    if len(overlaps) > 0:
        examples = list(overlaps.index[:5])
        raise AssertionError(
            f"Data leakage detected: {len(overlaps)} lesion_id values occur in "
            f"multiple splits (examples: {examples})."
        )


def assert_complete_assignment(
    frame: pd.DataFrame,
    expected_images: int,
    allowed_splits: Iterable[str] = config.SPLIT_NAMES,
) -> None:
    """Verify that every image is assigned exactly once to a known split."""

    if len(frame) != expected_images:
        raise AssertionError(
            f"Split assignment changed row count: {len(frame)} != {expected_images}"
        )
    if frame["image_id"].duplicated().any():
        raise AssertionError("Duplicate image_id values in split assignment")
    unknown = set(frame["split"].unique()) - set(allowed_splits)
    if unknown:
        raise AssertionError(f"Unknown split names: {sorted(unknown)}")
    if frame["split"].isna().any():
        raise AssertionError("Unassigned rows remain in split assignment")


def assign_splits(
    frame: pd.DataFrame,
    seed: int = config.RANDOM_SEED,
    stage1_folds: int = config.STAGE1_FOLDS,
    stage2_folds: int = config.STAGE2_FOLDS,
) -> pd.DataFrame:
    """Assign each row to train/val/test using lesion-grouped stratification."""

    if not {"image_id", "lesion_id", "label_index"}.issubset(frame.columns):
        raise ValueError(
            "assign_splits requires image_id, lesion_id and label_index columns"
        )
    work = frame.copy().reset_index(drop=True)
    expected = len(work)

    y = work["label_index"].to_numpy()
    groups = work["lesion_id"].to_numpy()

    stage1 = StratifiedGroupKFold(
        n_splits=stage1_folds, shuffle=True, random_state=seed
    )
    try:
        first_split = next(
            stage1.split(work[["image_id"]], y, groups=groups)
        )
    except ValueError as exc:  # pragma: no cover - only tiny datasets
        raise ValueError(
            "Stage 1 split failed. Each class needs enough distinct lesions for "
            f"{stage1_folds} folds. Original error: {exc}"
        ) from exc
    pool_indices, test_indices = first_split  # fold 0 -> test

    work["split"] = pd.NA
    work.loc[test_indices, "split"] = "test"

    pool = work.loc[pool_indices].reset_index(drop=False).rename(
        columns={"index": "_original_index"}
    )
    stage2 = StratifiedGroupKFold(
        n_splits=stage2_folds, shuffle=True, random_state=seed
    )
    try:
        second_split = next(
            stage2.split(
                pool[["image_id"]],
                pool["label_index"].to_numpy(),
                groups=pool["lesion_id"].to_numpy(),
            )
        )
    except ValueError as exc:  # pragma: no cover
        raise ValueError(
            "Stage 2 split failed. Each class needs enough distinct lesions for "
            f"{stage2_folds} folds. Original error: {exc}"
        ) from exc
    train_local, val_local = second_split

    train_indices = pool.loc[train_local, "_original_index"].to_numpy()
    val_indices = pool.loc[val_local, "_original_index"].to_numpy()
    work.loc[train_indices, "split"] = "train"
    work.loc[val_indices, "split"] = "val"

    work["split"] = work["split"].astype(str)
    # ``_original_index`` only exists on a slice; drop it if present.
    work = work.drop(columns=[c for c in work.columns if c.startswith("_")])

    assert_complete_assignment(work, expected)
    assert_no_lesion_overlap(work)

    LOGGER.info(
        "Split assigned: train=%d val=%d test=%d",
        int((work["split"] == "train").sum()),
        int((work["split"] == "val").sum()),
        int((work["split"] == "test").sum()),
    )
    return work


def split_statistics(frame: pd.DataFrame) -> Dict[str, object]:
    """Image, lesion and per-class counts for every partition."""

    stats: Dict[str, object] = {
        "total_images": int(len(frame)),
        "total_lesions": int(frame["lesion_id"].nunique()),
        "seed": int(config.RANDOM_SEED),
        "partitions": {},
        "verification": {},
    }
    for split_name in config.SPLIT_NAMES:
        subset = frame.loc[frame["split"] == split_name]
        per_class = (
            subset["label"].value_counts().reindex(list(config.LABEL_ORDER)).fillna(0)
        )
        part = {
            "images": int(len(subset)),
            "lesions": int(subset["lesion_id"].nunique()),
            "percentage_of_images": round(len(subset) / max(len(frame), 1) * 100, 2),
            "per_class": {code: int(per_class[code]) for code in config.LABEL_ORDER},
            "classes_present": int((per_class > 0).sum()),
        }
        stats["partitions"][split_name] = part  # type: ignore[index]

    lesions_by_split = frame.groupby("split")["lesion_id"].nunique().to_dict()
    stats["verification"] = {
        "lesion_overlap": int(
            (frame.groupby("lesion_id")["split"].nunique() > 1).sum()
        ),
        "images_assigned_once": bool(
            frame["image_id"].is_unique and not frame["split"].isna().any()
        ),
        "lesions_by_split": {str(k): int(v) for k, v in lesions_by_split.items()},
        "patient_level_leakage_possible": True,
        "patient_identifier_available": False,
    }
    return stats


def write_manifest(
    frame: pd.DataFrame,
    manifest_path: Path = config.SPLIT_MANIFEST_PATH,
    statistics_path: Path = config.SPLIT_STATS_PATH,
) -> Tuple[Path, Path]:
    """Write the split manifest and the statistics file.

    The manifest contains only ``image_id, lesion_id, diagnosis, split``.
    Its redistribution is subject to the verified HAM10000 terms (CC BY-NC 4.0)
    and it must not be committed to a public repository without review.
    """

    columns = ["image_id", "lesion_id", "diagnosis", "split"]
    manifest = frame.copy()
    manifest["diagnosis"] = manifest["label"]
    manifest = manifest[columns].sort_values(["split", "diagnosis", "image_id"])

    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)

    stats = split_statistics(frame)
    statistics_path = Path(statistics_path)
    statistics_path.parent.mkdir(parents=True, exist_ok=True)
    statistics_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Wrote split manifest to %s", manifest_path)
    return manifest_path, statistics_path


def load_manifest(path: Path = config.SPLIT_MANIFEST_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {path}. Run "
            "`python scripts/run_eda.py` or `python -m src.data.splitting` first."
        )
    frame = pd.read_csv(path)
    frame["label"] = frame["diagnosis"]
    frame["label_index"] = frame["label"].map(config.LABEL_INDEX).astype(int)
    return frame


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Create lesion-grouped splits")
    parser.add_argument(
        "--metadata", type=Path, default=config.PROCESSED_METADATA_PATH
    )
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--stage1-folds", type=int, default=config.STAGE1_FOLDS)
    parser.add_argument("--stage2-folds", type=int, default=config.STAGE2_FOLDS)
    args = parser.parse_args(list(argv) if argv is not None else None)

    from src.data.metadata import load_clean_metadata

    frame = load_clean_metadata(args.metadata)
    frame = assign_splits(
        frame,
        seed=args.seed,
        stage1_folds=args.stage1_folds,
        stage2_folds=args.stage2_folds,
    )
    manifest_path, stats_path = write_manifest(frame)
    stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    print(json.dumps(stats, indent=2))
    print(f"\nManifest: {manifest_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

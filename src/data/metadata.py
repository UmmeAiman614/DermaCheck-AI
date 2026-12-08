"""HAM10000 metadata loading, cleaning and validation.

The Dataverse copy of the metadata is a tab-separated file whose string
values are wrapped in double quotes.  This module normalises the values,
validates required columns, checks image availability and produces the
cleaned metadata used by the splitting and training stages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from config import config
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.metadata")

REQUIRED_COLUMNS = ("lesion_id", "image_id", "dx")
OPTIONAL_COLUMNS = ("dx_type", "age", "sex", "localization", "dataset")


def _strip_quotes(value: object) -> object:
    if isinstance(value, str):
        return value.strip().strip('"').strip()
    return value


def load_raw_metadata(path: Path = config.METADATA_PATH) -> pd.DataFrame:
    """Load the raw HAM10000 metadata file and normalise string values."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {path}. See data/README.md for download "
            "instructions from Harvard Dataverse."
        )
    separator = "\t" if path.suffix.lower() in {".tab", ".tsv"} else ","
    frame = pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False)
    for column in frame.columns:
        frame[column] = frame[column].map(_strip_quotes).replace({"": pd.NA})
    return frame


def clean_metadata(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Validate, normalise and de-duplicate metadata.

    Returns the cleaned frame (one row per image) and a dictionary of issues
    found.  Rows with an unknown diagnosis code are dropped and reported; they
    cannot be mapped to the seven-class label space.
    """

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Metadata is missing required columns: {missing}")

    work = frame.copy()
    for column in work.columns:
        work[column] = work[column].map(_strip_quotes)

    issues: Dict[str, object] = {
        "input_rows": int(len(work)),
        "missing_lesion_id": 0,
        "duplicate_image_ids": 0,
        "unknown_diagnosis": 0,
        "missing_optional_values": {},
    }

    # Missing lesion identifiers: treat each image as its own group to avoid
    # silently mixing unrelated images into one group.
    missing_lesion = work["lesion_id"].isna() | (work["lesion_id"].astype(str) == "")
    issues["missing_lesion_id"] = int(missing_lesion.sum())
    if missing_lesion.any():
        work.loc[missing_lesion, "lesion_id"] = (
            "NO_LESION_ID_" + work.loc[missing_lesion, "image_id"].astype(str)
        )
        LOGGER.warning(
            "%d rows had no lesion_id; each was assigned its own group.",
            int(missing_lesion.sum()),
        )

    duplicates = work["image_id"].duplicated(keep="first")
    issues["duplicate_image_ids"] = int(duplicates.sum())
    if duplicates.any():
        LOGGER.warning("Removed %d duplicate image_id rows.", int(duplicates.sum()))
        work = work.loc[~duplicates].copy()

    work["dx"] = work["dx"].astype(str).str.lower().str.strip()
    work["label"] = work["dx"].map(config.DX_TO_LABEL)
    unknown = work["label"].isna()
    issues["unknown_diagnosis"] = int(unknown.sum())
    if unknown.any():
        LOGGER.warning(
            "Removed %d rows with diagnosis codes outside the seven classes.",
            int(unknown.sum()),
        )
        work = work.loc[~unknown].copy()

    work["label_index"] = work["label"].map(config.LABEL_INDEX).astype(int)

    # Age / sex / localization are needed only for exploratory subgroup
    # analysis. Missing values are documented, not imputed for modelling.
    for column in ("age", "sex", "localization"):
        if column in work.columns:
            missing_count = int(work[column].isna().sum())
            issues["missing_optional_values"][column] = missing_count  # type: ignore[index]

    if "age" in work.columns:
        work["age"] = pd.to_numeric(work["age"], errors="coerce")

    work = work.reset_index(drop=True)
    work["image_id"] = work["image_id"].astype(str)
    work["lesion_id"] = work["lesion_id"].astype(str)

    issues["output_rows"] = int(len(work))
    issues["unique_lesions"] = int(work["lesion_id"].nunique())
    issues["unique_classes"] = int(work["label"].nunique())
    return work, issues


def attach_image_paths(
    frame: pd.DataFrame, images_dir: Path = config.IMAGES_DIR
) -> pd.DataFrame:
    """Add an ``image_path`` column and a ``file_exists`` flag."""

    images_dir = Path(images_dir)
    work = frame.copy()
    work["image_path"] = [
        str(images_dir / f"{image_id}.jpg") for image_id in work["image_id"]
    ]
    work["file_exists"] = [Path(path).is_file() for path in work["image_path"]]
    return work


def class_distribution(frame: pd.DataFrame, label_column: str = "label") -> pd.DataFrame:
    """Return counts, percentages and lesion counts per class."""

    grouped = (
        frame.groupby(label_column)
        .agg(images=("image_id", "count"), lesions=("lesion_id", "nunique"))
        .reindex(list(config.LABEL_ORDER))
        .fillna(0)
        .astype(int)
    )
    total = int(grouped["images"].sum()) or 1
    grouped["percentage"] = (grouped["images"] / total * 100).round(2)
    grouped = grouped.reset_index().rename(columns={label_column: "label"})
    grouped["name"] = grouped["label"].map(
        {code: info["name"] for code, info in config.LABEL_INFO.items()}
    )
    return grouped


def dataset_summary(frame: pd.DataFrame) -> Dict[str, object]:
    """Build a JSON-serialisable dataset summary."""

    distribution = class_distribution(frame)
    summary: Dict[str, object] = {
        "images": int(len(frame)),
        "unique_lesions": int(frame["lesion_id"].nunique()),
        "classes": int(frame["label"].nunique()),
        "class_distribution": distribution.to_dict(orient="records"),
        "missing_files": int((~frame["file_exists"]).sum())
        if "file_exists" in frame
        else None,
        "duplicate_image_ids": int(frame["image_id"].duplicated().sum()),
    }
    if "age" in frame.columns:
        summary["age"] = {
            "count": int(frame["age"].notna().sum()),
            "mean": float(frame["age"].mean(skipna=True)),
            "min": float(frame["age"].min(skipna=True)),
            "max": float(frame["age"].max(skipna=True)),
        }
    for column in ("sex", "localization", "dx_type"):
        if column in frame.columns:
            counts = frame[column].fillna("missing").value_counts().to_dict()
            summary[column] = {str(k): int(v) for k, v in counts.items()}
    return summary


def validate_dataset(
    frame: pd.DataFrame, images_dir: Path = config.IMAGES_DIR
) -> Dict[str, object]:
    """Check file availability and decode a few images to detect corruption."""

    import warnings

    from PIL import Image

    report: Dict[str, object] = {
        "metadata_rows": int(len(frame)),
        "missing_files": [],
        "unreadable_files": [],
        "small_images": [],
    }
    missing: List[str] = []
    unreadable: List[str] = []
    small: List[str] = []
    for image_path in frame["image_path"]:
        path = Path(image_path)
        if not path.is_file():
            missing.append(path.name)
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    width, height = image.size
                    image.convert("RGB")
            if min(width, height) < config.MIN_IMAGE_SIDE:
                small.append(path.name)
        except Exception:  # noqa: BLE001 - corrupted files are data, not crashes
            unreadable.append(path.name)

    report["missing_files"] = missing
    report["unreadable_files"] = unreadable
    report["small_images"] = small
    report["n_missing_files"] = len(missing)
    report["n_unreadable_files"] = len(unreadable)
    report["n_small_images"] = len(small)
    return report


def prepare_metadata(
    metadata_path: Path = config.METADATA_PATH,
    images_dir: Path = config.IMAGES_DIR,
    output_path: Path = config.PROCESSED_METADATA_PATH,
    validate_files: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Full metadata preparation used by the CLI and training script."""

    raw = load_raw_metadata(metadata_path)
    cleaned, issues = clean_metadata(raw)
    cleaned = attach_image_paths(cleaned, images_dir)
    summary = dataset_summary(cleaned)
    summary["cleaning_issues"] = issues

    if validate_files:
        validation = validate_dataset(cleaned, images_dir)
        summary["file_validation"] = {
            key: value
            for key, value in validation.items()
            if not isinstance(value, list)
        }
        summary["file_validation"]["examples_missing"] = validation["missing_files"][:10]
        summary["file_validation"]["examples_unreadable"] = validation["unreadable_files"][:10]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    summary_path = output_path.with_name("metadata_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Wrote cleaned metadata to %s", output_path)
    return cleaned, summary


def load_clean_metadata(path: Path = config.PROCESSED_METADATA_PATH) -> pd.DataFrame:
    """Load the cleaned metadata produced by :func:`prepare_metadata`."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned metadata not found: {path}. Run "
            "`python scripts/run_eda.py --prepare-only` or "
            "`python -m src.data.metadata` first."
        )
    return pd.read_csv(path)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare HAM10000 metadata")
    parser.add_argument("--metadata", type=Path, default=config.METADATA_PATH)
    parser.add_argument("--images-dir", type=Path, default=config.IMAGES_DIR)
    parser.add_argument("--output", type=Path, default=config.PROCESSED_METADATA_PATH)
    parser.add_argument(
        "--skip-file-validation",
        action="store_true",
        help="Do not check that every image file exists (useful before download).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    frame, summary = prepare_metadata(
        metadata_path=args.metadata,
        images_dir=args.images_dir,
        output_path=args.output,
        validate_files=not args.skip_file_validation,
    )
    print(json.dumps(summary, indent=2)[:4000])
    print(f"\nPrepared {len(frame)} rows -> {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

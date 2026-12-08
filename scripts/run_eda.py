#!/usr/bin/env python3
"""Exploratory data analysis on the real HAM10000 metadata.

Usage:
    python scripts/run_eda.py

Outputs (all derived from the actual metadata file):
    evaluation/plots/class_distribution.png
    evaluation/plots/age_distribution.png
    evaluation/plots/localization_distribution.png
    evaluation/plots/lesions_per_class.png
    evaluation/results/eda_summary.json
    docs/eda_findings.md

No values are hard-coded: the script fails rather than invent statistics when
the metadata is missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config  # noqa: E402
from src.data.metadata import class_distribution, load_clean_metadata  # noqa: E402

PLOTS = config.PLOTS_DIR
RESULTS = config.RESULTS_DIR


def _save(fig, name: str) -> Path:
    path = PLOTS / name
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> int:
    if not config.PROCESSED_METADATA_PATH.exists():
        print(
            "Clean metadata missing. Run:\n"
            "  python -m src.data.metadata --skip-file-validation",
            file=sys.stderr,
        )
        return 2

    frame = load_clean_metadata()
    PLOTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    distribution = class_distribution(frame)
    summary = {
        "images": int(len(frame)),
        "lesions": int(frame["lesion_id"].nunique()),
        "classes": distribution.to_dict(orient="records"),
        "age": {
            "count": int(frame["age"].notna().sum()),
            "missing": int(frame["age"].isna().sum()),
            "mean": round(float(frame["age"].mean()), 2),
            "median": round(float(frame["age"].median()), 2),
            "min": round(float(frame["age"].min()), 2),
            "max": round(float(frame["age"].max()), 2),
        },
        "sex": frame["sex"].value_counts().to_dict(),
        "localization": frame["localization"].value_counts().to_dict(),
        "diagnosis_type": frame["dx_type"].value_counts().to_dict(),
        "images_per_lesion": {
            "mean": round(float(frame.groupby("lesion_id").size().mean()), 3),
            "max": int(frame.groupby("lesion_id").size().max()),
        },
        "images_per_class": distribution.set_index("label")["images"].to_dict(),
        "lesions_per_class": distribution.set_index("label")["lesions"].to_dict(),
    }
    (RESULTS / "eda_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(distribution["label"], distribution["images"], color="#2563EB")
    ax.set_title("HAM10000 images per diagnostic category")
    ax.set_ylabel("Images")
    for x, value in enumerate(distribution["images"]):
        ax.text(x, value + max(distribution["images"]) * 0.01, str(value), ha="center")
    _save(fig, "class_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(distribution["label"], distribution["lesions"], color="#0EA5E9")
    ax.set_title("HAM10000 unique lesions per diagnostic category")
    ax.set_ylabel("Lesions")
    _save(fig, "lesions_per_class.png")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.hist(frame["age"].dropna(), bins=30, color="#2563EB", edgecolor="white")
    ax.set_title("Age distribution (images with recorded age)")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Images")
    _save(fig, "age_distribution.png")

    top_localizations = frame["localization"].value_counts().head(10).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(top_localizations.index, top_localizations.values, color="#1D4ED8")
    ax.set_title("Top 10 lesion localisations")
    ax.set_xlabel("Images")
    _save(fig, "localization_distribution.png")

    lines = [
        "# EDA findings (generated)",
        "",
        "These numbers are computed directly from the downloaded HAM10000 metadata",
        "by `scripts/run_eda.py`. Do not edit by hand.",
        "",
        f"- Images: **{summary['images']}** across **{summary['lesions']}** lesions.",
        f"- Mean images per lesion: **{summary['images_per_lesion']['mean']}** "
        f"(maximum {summary['images_per_lesion']['max']}).",
        f"- Age recorded for {summary['age']['count']} images; "
        f"{summary['age']['missing']} missing. Median "
        f"{summary['age']['median']} years (range {summary['age']['min']}–"
        f"{summary['age']['max']}).",
        "",
        "## Class distribution",
        "",
        "| Category | Images | % | Lesions |",
        "|---|---|---|---|",
    ]
    for row in distribution.to_dict(orient="records"):
        lines.append(
            f"| {row['label']} | {row['images']} | {row['percentage']:.2f} | "
            f"{row['lesions']} |"
        )
    lines += [
        "",
        "## Implications for modelling",
        "",
        f"- The largest class (NV) has {int(distribution['images'].max())} images and "
        f"the smallest has {int(distribution['images'].min())}: class-weighted loss "
        "and macro-F1 reporting are required.",
        "- Multiple images can belong to one lesion, so random image-level splitting",
        "  would leak lesion identity. The pipeline therefore groups by `lesion_id`.",
        "- Age is sometimes missing; it is used only for description, never as a",
        "  model input.",
        "",
        f"Plots: `{PLOTS}`",
    ]
    (config.PROJECT_ROOT / "docs" / "eda_findings.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2)[:3000])
    print(f"\nWrote plots to {PLOTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Environment and repository sanity check.

Usage:
    python scripts/setup.py

This script never downloads the dataset and never installs packages.  It checks
that Python, the optional ML dependencies and the expected directories are in
place, so problems are visible before a long training run.
"""

from __future__ import annotations

import importlib
import json
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config  # noqa: E402

REQUIRED = ("numpy", "pandas", "sklearn", "PIL", "requests")
OPTIONAL = ("tensorflow", "streamlit", "matplotlib", "seaborn", "dotenv")


def _version(module_name: str) -> str:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        return f"MISSING ({type(exc).__name__})"
    return getattr(module, "__version__", "installed")


def main() -> int:
    report = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in REQUIRED + OPTIONAL},
        "paths": {
            "project_root": str(PROJECT_ROOT),
            "metadata": config.METADATA_PATH.exists(),
            "clean_metadata": config.PROCESSED_METADATA_PATH.exists(),
            "image_directory": config.IMAGES_DIR.exists(),
            "split_manifest": config.SPLIT_MANIFEST_PATH.exists(),
            "trained_model": config.MODEL_PATH.exists(),
            "llm_configured": config.get_llm_config().is_configured,
        },
    }
    print(json.dumps(report, indent=2))

    problems = []
    if sys.version_info < (3, 10):
        problems.append("Python 3.10 or newer is required.")
    for name in REQUIRED:
        if report["packages"][name].startswith("MISSING"):
            problems.append(f"Required package missing: {name}")
    for name in ("tensorflow", "streamlit"):
        if report["packages"][name].startswith("MISSING"):
            problems.append(
                f"Optional package missing: {name} (needed for training/app)."
            )
    if not config.METADATA_PATH.exists():
        problems.append(
            "Dataset metadata not found. Run: python -m src.data.download "
            "--accept-cc-by-nc --skip-images"
        )
    if not config.SPLIT_MANIFEST_PATH.exists():
        problems.append(
            "Split manifest not found. Run: python -m src.data.metadata && "
            "python -m src.data.splitting"
        )

    if problems:
        print("\nIssues:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    notes = []
    if not report["paths"]["image_directory"]:
        notes.append(
            "Extracted images are not present yet; training/evaluation will "
            "fail until `python -m src.data.download --accept-cc-by-nc` finishes."
        )
    if not report["paths"]["trained_model"]:
        notes.append(
            "No trained model yet; the app will show its explicit "
            "model-unavailable state."
        )
    if not report["paths"]["llm_configured"]:
        notes.append(
            "LLM is not configured; explanations will use the approved static "
            "fact-sheet fallback."
        )
    if notes:
        print("\nNotes:")
        for note in notes:
            print(f"  - {note}")
    print("\nCore environment looks ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

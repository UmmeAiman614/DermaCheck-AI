#!/usr/bin/env python3
"""Train the DermaCheck AI MobileNetV2 model.

This is a thin wrapper around ``src.model.train`` so the documented command
works from the repository root:

    python scripts/train_model.py
    python scripts/train_model.py --smoke-test
    python scripts/train_model.py --dry-run

Real training requires the extracted HAM10000 images and the split manifest.
The smoke test writes only ``models/checkpoints/smoke_test.keras`` and its
metrics must never be reported as final results.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.train import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Evaluate the frozen DermaCheck AI model.

    python scripts/evaluate_model.py --partitions val
    python scripts/evaluate_model.py --partitions val,test --final

The test partition is protected: it can only be evaluated with ``--final`` and
is recorded once. Threshold selection always uses validation data only.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.evaluate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

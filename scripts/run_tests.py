#!/usr/bin/env python3
"""Run the test suite with a readable summary.

    python scripts/run_tests.py            # all tests
    python scripts/run_tests.py -k llm     # subset
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    arguments = [str(PROJECT_ROOT / "tests"), "-q", *args]
    return int(pytest.main(arguments))


if __name__ == "__main__":
    raise SystemExit(main())

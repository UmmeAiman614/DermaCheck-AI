#!/usr/bin/env python3
"""Response-time measurement for the DermaCheck AI pipeline.

Usage:
    python scripts/performance_test.py --runs 20

What is measured:
    * upload validation and decoding (synthetic in-memory images);
    * CNN inference end-to-end (preprocessing + forward pass), only if the
      trained model exists;
    * static explanation fallback latency for all seven categories;
    * LLM latency is NOT measured here. Use ``scripts/evaluate_llm.py --live``
      with an API key for real provider latency.

The script refuses to invent numbers: without a model it records
``model_available: false`` and omits inference statistics.
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config  # noqa: E402


def _percentiles(values: list[float]) -> dict:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return {
        "runs": len(ordered),
        "median_ms": round(statistics.median(ordered), 1),
        "mean_ms": round(statistics.mean(ordered), 1),
        "p95_ms": round(ordered[index], 1),
        "max_ms": round(max(ordered), 1),
    }


def _synthetic_jpeg(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    array = rng.integers(40, 210, size=(450, 600, 3), dtype=np.uint8)
    mask = (np.mgrid[0:450, 0:600][0] - 225) ** 2 + (
        np.mgrid[0:450, 0:600][1] - 300
    ) ** 2 < 130**2
    array[mask] = (70, 40, 50)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure DermaCheck AI latency")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument(
        "--output", type=Path, default=config.PERFORMANCE_DIR / "latency_report.json"
    )
    args = parser.parse_args(argv)
    runs = max(1, args.runs)

    from src.app.image_validator import validate_upload

    report: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "cpu_count": __import__("os").cpu_count(),
        "runs_requested": runs,
        "model_available": config.MODEL_PATH.exists(),
        "note": (
            "Synthetic images are used only for timing. No accuracy claims are "
            "derived from this script."
        ),
    }

    validation_times = []
    for index in range(runs):
        data = _synthetic_jpeg(index)
        started = time.perf_counter()
        result = validate_upload(f"timing_{index}.jpg", data, "image/jpeg")
        elapsed = (time.perf_counter() - started) * 1000
        if not result.ok:
            raise RuntimeError(f"Timing image rejected: {result.code}")
        validation_times.append(elapsed)
    report["upload_validation"] = _percentiles(validation_times)

    fallback_times = []
    from src.llm.fact_sheets import get_fact_sheet
    from src.llm.provider import LLMResponse
    from src.llm.fallback import ExplanationService

    class _Offline:
        is_available = False

        def complete(self, messages):  # pragma: no cover
            raise AssertionError("offline")

    service = ExplanationService(provider=_Offline())
    for code in config.LABEL_ORDER:
        started = time.perf_counter()
        service.explain(code, 0.8)
        fallback_times.append((time.perf_counter() - started) * 1000)
    report["static_explanation"] = _percentiles(fallback_times)

    if config.MODEL_PATH.exists():
        from src.app.image_validator import validate_upload as _validate
        from src.model.predict import DermaCheckPredictor

        predictor = DermaCheckPredictor(model_path=config.MODEL_PATH)
        inference_times = []
        for index in range(runs):
            data = _synthetic_jpeg(index)
            validation = _validate(f"timing_{index}.jpg", data, "image/jpeg")
            if not validation.ok or validation.image is None:
                raise RuntimeError("Timing image failed validation")
            started = time.perf_counter()
            predictor.predict_image(validation.image)
            inference_times.append((time.perf_counter() - started) * 1000)
        report["cnn_inference"] = _percentiles(inference_times)
    else:
        report["cnn_inference"] = None
        report["model_note"] = (
            "Trained model not present. CNN inference latency was not measured; "
            "no estimate is reported."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

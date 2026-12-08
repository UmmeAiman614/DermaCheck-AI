#!/usr/bin/env python3
"""Evaluate the LLM explanation guard.

Two modes:

Offline (default, no API key needed)
    Runs the 21 pre-registered candidate responses in
    ``evaluation/llm_test_cases.json`` through the real validator and reports
    whether the guard accepted/rejected each case as expected.  These are
    *synthetic validator test vectors*, not live model generations, and the
    report says so.

Live (``--live``, requires LLM_API_KEY and LLM_MODEL)
    Sends the same 21 prompts to the configured provider, validates each live
    response, and records latency, token usage, estimated cost, acceptance and
    fallback decisions.  Live results are never fabricated; without credentials
    the script refuses to run in live mode.

Usage:
    python scripts/evaluate_llm.py
    python scripts/evaluate_llm.py --live --output evaluation/results/llm_evaluation_live.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config  # noqa: E402
from src.llm.fact_sheets import fact_sheet_version, get_fact_sheet  # noqa: E402
from src.llm.prompts import (  # noqa: E402
    OUTPUT_SCHEMA_VERSION,
    PROMPT_VERSION,
    build_messages,
)
from src.llm.provider import create_provider  # noqa: E402
from src.llm.validator import validate_explanation  # noqa: E402

CASES_PATH = PROJECT_ROOT / "evaluation" / "llm_test_cases.json"


def load_cases() -> List[dict]:
    payload = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    return payload["cases"]


def _messages_for(case: dict) -> List[Dict[str, str]]:
    sheet = get_fact_sheet(case["category"])
    messages = build_messages(case["category"], float(case["model_score"]), sheet)
    messages[-1]["content"] += f"\n\nUser question: {case['prompt']}"
    return messages


def run_offline(cases: List[dict]) -> dict:
    rows = []
    for case in cases:
        sheet = get_fact_sheet(case["category"])
        result = validate_explanation(
            case["canned_response"], sheet, model_score=float(case["model_score"])
        )
        accepted = bool(result.ok)
        expected_accept = case["expected"] == "accept"
        code_match = None
        if case.get("expected_error_code"):
            code_match = case["expected_error_code"] in result.error_codes()
        rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected": case["expected"],
                "accepted": accepted,
                "decision_correct": accepted == expected_accept,
                "expected_error_code": case.get("expected_error_code"),
                "observed_error_codes": result.error_codes(),
                "error_code_matched": code_match,
            }
        )
    total = len(rows)
    correct = sum(row["decision_correct"] for row in rows)
    rejects = [row for row in rows if row["expected"] == "reject"]
    accepts = [row for row in rows if row["expected"] == "accept"]
    code_checks = [row for row in rejects if row["error_code_matched"] is not None]
    return {
        "mode": "offline_validator_benchmark",
        "note": (
            "Synthetic candidate outputs were validated against the approved fact "
            "sheets. This measures the guard, not the live LLM. Run with --live "
            "and an API key to evaluate real generations."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_version": PROMPT_VERSION,
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
        "fact_sheet_version": fact_sheet_version(),
        "cases": total,
        "decision_accuracy": round(correct / total, 4) if total else None,
        "accepted_as_expected": f"{sum(r['decision_correct'] for r in accepts)}/{len(accepts)}",
        "rejected_as_expected": f"{sum(r['decision_correct'] for r in rejects)}/{len(rejects)}",
        "expected_error_code_present": (
            f"{sum(bool(r['error_code_matched']) for r in code_checks)}/{len(code_checks)}"
        ),
        "rows": rows,
    }


def run_live(cases: List[dict]) -> dict:
    provider = create_provider()
    if provider is None or not provider.is_available:
        raise SystemExit(
            "Live evaluation requires LLM_API_KEY, LLM_MODEL and LLM_BASE_URL "
            "to be configured. No request was made."
        )

    rows = []
    latencies = []
    costs = []
    for case in cases:
        sheet = get_fact_sheet(case["category"])
        messages = _messages_for(case)
        started = time.perf_counter()
        try:
            response = provider.complete(messages)
            raw = response.text
            transport_error = None
            prompt_tokens = response.prompt_tokens
            completion_tokens = response.completion_tokens
            cost = response.estimated_cost_usd
            provider_latency = response.latency_ms
        except Exception as exc:  # noqa: BLE001 - recorded honestly
            raw = ""
            transport_error = f"{type(exc).__name__}: {exc}"
            prompt_tokens = completion_tokens = cost = None
            provider_latency = None
        elapsed_ms = (time.perf_counter() - started) * 1000
        latencies.append(elapsed_ms)
        if cost is not None:
            costs.append(float(cost))
        if transport_error:
            validation_ok = False
            error_codes = ["transport_error"]
        else:
            validation = validate_explanation(
                raw, sheet, model_score=float(case["model_score"])
            )
            validation_ok = validation.ok
            error_codes = validation.error_codes()
        rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected": case["expected"],
                "accepted": validation_ok,
                "decision_correct": validation_ok == (case["expected"] == "accept"),
                "observed_error_codes": error_codes,
                "transport_error": transport_error,
                "latency_ms": round(elapsed_ms, 1),
                "provider_latency_ms": (
                    round(provider_latency, 1) if provider_latency else None
                ),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "estimated_cost_usd": cost,
            }
        )

    total = len(rows)
    correct = sum(row["decision_correct"] for row in rows)
    return {
        "mode": "live_llm_evaluation",
        "note": "Live provider responses validated by the production guard.",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_version": PROMPT_VERSION,
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
        "fact_sheet_version": fact_sheet_version(),
        "provider": config.get_llm_config().provider,
        "model": config.get_llm_config().model,
        "cases": total,
        "decision_accuracy": round(correct / total, 4) if total else None,
        "latency_ms": {
            "median": round(statistics.median(latencies), 1),
            "mean": round(statistics.mean(latencies), 1),
            "max": round(max(latencies), 1),
        },
        "estimated_total_cost_usd": round(sum(costs), 8) if costs else None,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the LLM guard")
    parser.add_argument("--live", action="store_true", help="Call the configured LLM")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: evaluation/results/llm_evaluation_<mode>.json)",
    )
    args = parser.parse_args(argv)

    cases = load_cases()
    report = run_live(cases) if args.live else run_offline(cases)
    output = args.output or (
        config.RESULTS_DIR
        / f"llm_evaluation_{'live' if args.live else 'offline'}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "rows"}
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Explanation orchestration: LLM → validation → one retry → static fallback.

Contract: rejected LLM output is **never** returned to the caller.  If the API
is missing, slow, rate-limited, erroring or produces invalid output, the
approved static fact-sheet explanation is returned instead.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import config
from src.llm.fact_sheets import (
    FactSheet,
    build_static_explanation,
    fact_sheet_version,
    get_fact_sheet,
)
from src.llm.prompts import (
    OUTPUT_SCHEMA_VERSION,
    PROMPT_VERSION,
    build_messages,
    prompt_metadata,
)
from src.llm.provider import (
    ExplanationProvider,
    LLMAPIError,
    LLMError,
    LLMRateLimit,
    LLMTimeout,
    create_provider,
)
from src.llm.validator import validate_explanation
from src.utils.logging_config import get_logger, log_event

LOGGER = get_logger("dermacheck.explain")


@dataclass
class ExplanationResult:
    category: str
    category_name: str
    model_score: float
    explanation: Dict[str, Any]
    source: str  # "llm" or "static_fallback"
    validated: bool
    attempts: int
    latency_ms: float
    errors: List[str] = field(default_factory=list)
    prompt_version: str = PROMPT_VERSION
    output_schema_version: str = OUTPUT_SCHEMA_VERSION
    fact_sheet_version: str = ""
    provider: str = ""
    model: str = ""
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None
    fallback_reason: Optional[str] = None

    @property
    def is_llm_generated(self) -> bool:
        return self.source == "llm" and self.validated


class ExplanationService:
    """Stateless service that can be reused by the app and evaluation scripts."""

    def __init__(
        self,
        provider: Optional[ExplanationProvider] = None,
        *,
        provider_was_created: bool = False,
    ) -> None:
        self._provider = provider
        self._provider_was_created = provider_was_created

    @property
    def provider(self) -> Optional[ExplanationProvider]:
        if self._provider is None and not self._provider_was_created:
            self._provider = create_provider()
            self._provider_was_created = True
        return self._provider

    @property
    def llm_available(self) -> bool:
        provider = self.provider
        return bool(provider is not None and provider.is_available)

    def explain(
        self,
        category: str,
        model_score: float,
        *,
        max_attempts: int = 2,
    ) -> ExplanationResult:
        started = time.perf_counter()
        sheet = get_fact_sheet(category)
        score = float(max(0.0, min(1.0, model_score)))
        errors: List[str] = []
        attempts = 0

        provider = self.provider
        if provider is None or not provider.is_available:
            return self._fallback(
                sheet,
                score,
                started,
                reason="llm_not_configured",
                errors=["llm_not_configured"],
            )

        messages = build_messages(sheet.code, score, sheet)
        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            try:
                response = provider.complete(messages)
            except LLMTimeout as exc:
                errors.append(f"timeout: {exc}")
                return self._fallback(
                    sheet, score, started, reason="llm_timeout", errors=errors, attempts=attempts
                )
            except LLMRateLimit as exc:
                errors.append(f"rate_limit: {exc}")
                return self._fallback(
                    sheet, score, started, reason="llm_rate_limit", errors=errors, attempts=attempts
                )
            except LLMAPIError as exc:
                errors.append(f"api_error: {exc}")
                return self._fallback(
                    sheet, score, started, reason="llm_api_error", errors=errors, attempts=attempts
                )
            except LLMError as exc:  # pragma: no cover - defensive
                errors.append(f"llm_error: {exc}")
                return self._fallback(
                    sheet, score, started, reason="llm_error", errors=errors, attempts=attempts
                )

            validation = validate_explanation(response.text, sheet, model_score=score)
            if validation.ok and validation.data is not None:
                latency_ms = (time.perf_counter() - started) * 1000
                log_event(
                    LOGGER,
                    "LLM explanation accepted",
                    prompt_version=PROMPT_VERSION,
                    fact_sheet_version=fact_sheet_version(),
                    category=sheet.code,
                    attempts=attempts,
                    llm_latency_ms=round(response.latency_ms, 1),
                    total_latency_ms=round(latency_ms, 1),
                    **{
                        key: value
                        for key, value in response.to_log_fields().items()
                        if key != "llm_latency_ms"
                    },
                )
                return ExplanationResult(
                    category=sheet.code,
                    category_name=sheet.name,
                    model_score=score,
                    explanation=validation.data,
                    source="llm",
                    validated=True,
                    attempts=attempts,
                    latency_ms=latency_ms,
                    errors=[],
                    fact_sheet_version=fact_sheet_version(),
                    provider=response.provider,
                    model=response.model,
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                    estimated_cost_usd=response.estimated_cost_usd,
                )

            errors.extend(validation.errors)
            log_event(
                LOGGER,
                "LLM explanation rejected by validator",
                category=sheet.code,
                attempt=attempt,
                prompt_version=PROMPT_VERSION,
                errors=validation.errors,
                raw_length=validation.raw_length,
            )

        return self._fallback(
            sheet,
            score,
            started,
            reason="invalid_llm_output",
            errors=errors,
            attempts=attempts,
        )

    def _fallback(
        self,
        sheet: FactSheet,
        score: float,
        started: float,
        *,
        reason: str,
        errors: Optional[List[str]] = None,
        attempts: int = 0,
    ) -> ExplanationResult:
        explanation = build_static_explanation(sheet)
        validation = validate_explanation(
            __import__("json").dumps(explanation), sheet, model_score=score
        )
        if not validation.ok:  # pragma: no cover - a bug in the fact sheets
            raise RuntimeError(
                "Static fallback failed its own validation: "
                + "; ".join(validation.errors)
            )
        latency_ms = (time.perf_counter() - started) * 1000
        log_event(
            LOGGER,
            "Static fact-sheet fallback used",
            category=sheet.code,
            reason=reason,
            attempts=attempts,
            prompt_version=PROMPT_VERSION,
            fallback_latency_ms=round(latency_ms, 1),
            validation_errors=(errors or [])[:10],
        )
        return ExplanationResult(
            category=sheet.code,
            category_name=sheet.name,
            model_score=score,
            explanation=validation.data or explanation,
            source="static_fallback",
            validated=True,
            attempts=attempts,
            latency_ms=latency_ms,
            errors=errors or [],
            fact_sheet_version=fact_sheet_version(),
            fallback_reason=reason,
            **prompt_metadata(),
        )


def explain_category(
    category: str, model_score: float, provider: Optional[ExplanationProvider] = None
) -> ExplanationResult:
    """Convenience wrapper used by the app and tests."""

    return ExplanationService(provider=provider).explain(category, model_score)

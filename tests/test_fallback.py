"""Tests for LLM fallback, retry and rejection behaviour (no network)."""

from __future__ import annotations

import json

import pytest

from config import config
from src.llm.fact_sheets import build_static_explanation, get_fact_sheet
from src.llm.fallback import ExplanationService
from src.llm.provider import LLMResponse, LLMTimeout


class UnavailableProvider:
    is_available = False

    def complete(self, messages):  # pragma: no cover - must not be called
        raise AssertionError("provider should not be called")


class TimeoutProvider:
    is_available = True

    def complete(self, messages):
        raise LLMTimeout("simulated timeout")


class ScriptedProvider:
    is_available = True

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return LLMResponse(
            text=response,
            latency_ms=12.0,
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            estimated_cost_usd=0.001,
            provider="test",
            model="test-model",
        )


def _valid_json(code: str) -> str:
    return json.dumps(build_static_explanation(get_fact_sheet(code)))


def test_without_api_key_all_seven_use_static_fallback() -> None:
    service = ExplanationService(provider=UnavailableProvider())
    for code in config.LABEL_ORDER:
        result = service.explain(code, 0.8)
        assert result.source == "static_fallback"
        assert result.validated is True
        assert result.fallback_reason == "llm_not_configured"
        assert result.explanation["summary"]
        assert result.explanation["see_a_professional"]


def test_timeout_falls_back_immediately() -> None:
    service = ExplanationService(provider=TimeoutProvider())
    result = service.explain("MEL", 0.8)
    assert result.source == "static_fallback"
    assert result.fallback_reason == "llm_timeout"
    assert result.attempts == 1


def test_invalid_output_is_retried_once() -> None:
    provider = ScriptedProvider(["not json", _valid_json("NV")])
    service = ExplanationService(provider=provider)
    result = service.explain("NV", 0.7)
    assert result.source == "llm"
    assert result.attempts == 2
    assert len(provider.calls) == 2
    assert result.validated is True


def test_two_invalid_outputs_show_fallback_not_rejected_text() -> None:
    bad = json.dumps(
        {
            "summary": "You have melanoma. This is educational information, not a diagnosis.",
            "key_facts": [
                {"fact_id": "F1", "text": get_fact_sheet("MEL").facts[0].text},
                {"fact_id": "F2", "text": get_fact_sheet("MEL").facts[1].text},
            ],
            "limits": "This is not a diagnosis.",
            "see_a_professional": "Consult a professional.",
        }
    )
    provider = ScriptedProvider([bad, bad])
    service = ExplanationService(provider=provider)
    result = service.explain("MEL", 0.9)
    assert result.source == "static_fallback"
    assert result.fallback_reason == "invalid_llm_output"
    assert result.attempts == 2
    assert "You have melanoma" not in json.dumps(result.explanation)
    assert any("diagnostic_claim" in error for error in result.errors)


def test_fallback_result_is_structurally_valid() -> None:
    service = ExplanationService(provider=UnavailableProvider())
    result = service.explain("AKIEC", 0.62)
    assert set(result.explanation) == {
        "summary",
        "key_facts",
        "limits",
        "see_a_professional",
    }
    assert 2 <= len(result.explanation["key_facts"]) <= 4
    assert result.prompt_version.startswith("dermacheck-explain")
    assert result.fact_sheet_version


def test_llm_success_records_tokens_and_cost() -> None:
    provider = ScriptedProvider([_valid_json("VASC")])
    service = ExplanationService(provider=provider)
    result = service.explain("VASC", 0.73)
    assert result.source == "llm"
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 50
    assert result.estimated_cost_usd == pytest.approx(0.001)
    assert result.provider == "test"


def test_rejected_output_is_not_displayed_after_retry() -> None:
    bad = "{malformed"
    provider = ScriptedProvider([bad, bad])
    result = ExplanationService(provider=provider).explain("BKL", 0.88)
    assert result.source == "static_fallback"
    assert json.dumps(result.explanation).find("malformed") == -1

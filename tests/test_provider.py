"""Tests for the provider-independent HTTP client (mocked, no network)."""

from __future__ import annotations

import json

import pytest
import requests

from config import config
from src.llm.provider import (
    LLMAPIError,
    LLMRateLimit,
    LLMTimeout,
    OpenAICompatibleProvider,
    assert_text_only,
)

MESSAGES = [
    {"role": "system", "content": "You are an educational assistant."},
    {"role": "user", "content": "Category MEL. Explain using the approved facts."},
]


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text
        self.headers = {}

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _config():
    return config.LLMConfig(
        provider="test",
        api_key="test-key",
        model="test-model",
        base_url="https://llm.example.test/v1",
        timeout_seconds=1.0,
        max_output_tokens=100,
        max_retries=1,
    )


def test_successful_completion_parses_text_and_usage() -> None:
    body = {
        "choices": [{"message": {"content": '{"summary": "ok"}'}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    session = FakeSession([FakeResponse(200, body)])
    provider = OpenAICompatibleProvider(config_override=_config(), session=session)
    response = provider.complete(MESSAGES)
    assert response.text == '{"summary": "ok"}'
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 5
    assert response.total_tokens == 15
    assert response.latency_ms >= 0
    assert session.calls[0]["url"].endswith("/chat/completions")
    assert session.calls[0]["timeout"] == 1.0
    assert "data:image" not in json.dumps(session.calls[0]["json"]).lower()


def test_rate_limit_is_raised() -> None:
    session = FakeSession([FakeResponse(429, {}, "too many requests")])
    provider = OpenAICompatibleProvider(config_override=_config(), session=session)
    with pytest.raises(LLMRateLimit):
        provider.complete(MESSAGES)


def test_timeout_is_raised() -> None:
    session = FakeSession([requests.Timeout("slow")])
    provider = OpenAICompatibleProvider(config_override=_config(), session=session)
    with pytest.raises(LLMTimeout):
        provider.complete(MESSAGES)


def test_api_error_is_raised() -> None:
    session = FakeSession([FakeResponse(500, {}, "server error")])
    provider = OpenAICompatibleProvider(config_override=_config(), session=session)
    with pytest.raises(LLMAPIError):
        provider.complete(MESSAGES)


def test_json_mode_is_dropped_if_provider_rejects_it() -> None:
    body = {"choices": [{"message": {"content": "{}"}}]}
    session = FakeSession([FakeResponse(400, {}, "response_format not supported"), FakeResponse(200, body)])
    provider = OpenAICompatibleProvider(config_override=_config(), session=session)
    response = provider.complete(MESSAGES)
    assert response.text == "{}"
    assert "response_format" in session.calls[0]["json"]
    assert "response_format" not in session.calls[1]["json"]


def test_missing_configuration_cannot_call() -> None:
    provider = OpenAICompatibleProvider(config_override=config.LLMConfig(api_key="", model=""))
    assert provider.is_available is False
    with pytest.raises(LLMAPIError):
        provider.complete(MESSAGES)


def test_text_only_guard_rejects_image_data() -> None:
    with pytest.raises(ValueError):
        assert_text_only([{"role": "user", "content": "data:image/png;base64,AAAA"}])
    with pytest.raises(ValueError):
        assert_text_only([{"role": "user", "content": b"binary"}])
    assert_text_only(MESSAGES)

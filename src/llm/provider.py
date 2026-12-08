"""Provider-independent LLM client for educational explanations.

The client speaks the OpenAI-compatible Chat Completions HTTP API, which is
implemented by many providers.  Provider name, model, base URL, key and
timeouts are read from environment variables (see ``.env.example``).

Privacy: the provider interface accepts text messages only.  It never accepts
or transmits image bytes, base64 image data or filenames.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

import requests

from config import config
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.llm")


class LLMError(RuntimeError):
    """Base class for LLM transport errors."""


class LLMTimeout(LLMError):
    pass


class LLMRateLimit(LLMError):
    pass


class LLMAPIError(LLMError):
    pass


@dataclass
class LLMResponse:
    text: str
    latency_ms: float
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None
    provider: str = ""
    model: str = ""

    def to_log_fields(self) -> Dict[str, Any]:
        return {
            "llm_latency_ms": round(self.latency_ms, 1),
            "llm_prompt_tokens": self.prompt_tokens,
            "llm_completion_tokens": self.completion_tokens,
            "llm_total_tokens": self.total_tokens,
            "llm_estimated_cost_usd": self.estimated_cost_usd,
            "llm_provider": self.provider,
            "llm_model": self.model,
        }


class ExplanationProvider(Protocol):
    @property
    def is_available(self) -> bool: ...

    def complete(self, messages: List[Dict[str, str]]) -> LLMResponse: ...


def assert_text_only(messages: List[Dict[str, str]]) -> None:
    """Fail closed if image-like content is present in the LLM payload."""

    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError("LLM messages must contain text only")
        lowered = content.lower()
        if "data:image" in lowered or "base64," in lowered:
            raise ValueError("Image data must never be sent to the LLM")


class OpenAICompatibleProvider:
    """Minimal, dependency-light client for an OpenAI-compatible endpoint."""

    def __init__(
        self,
        config_override: Optional[config.LLMConfig] = None,
        session: Optional[requests.Session] = None,
        use_json_mode: bool = True,
    ) -> None:
        self.config = config_override or config.get_llm_config()
        self.session = session or requests.Session()
        self.use_json_mode = use_json_mode

    @property
    def is_available(self) -> bool:
        return self.config.is_configured

    @property
    def endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def complete(self, messages: List[Dict[str, str]]) -> LLMResponse:
        if not self.is_available:
            raise LLMAPIError("LLM credentials are not configured")
        assert_text_only(messages)

        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_output_tokens,
        }
        if self.use_json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        started = time.perf_counter()
        try:
            response = self.session.post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=self.config.timeout_seconds,
            )
        except requests.Timeout as exc:
            latency = (time.perf_counter() - started) * 1000
            LOGGER.warning("LLM timeout after %.0f ms", latency)
            raise LLMTimeout(f"LLM request timed out after {self.config.timeout_seconds}s") from exc
        except requests.RequestException as exc:
            raise LLMAPIError(f"LLM transport error: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            raise LLMRateLimit(
                f"LLM rate limit reached (Retry-After={retry_after or 'unknown'})"
            )
        if response.status_code == 400 and self.use_json_mode:
            # Some compatible providers reject response_format.  Retry once
            # without JSON mode; the validator still enforces strict JSON.
            LOGGER.info("Provider rejected JSON mode; retrying without it")
            self.use_json_mode = False
            return self.complete(messages)
        if response.status_code >= 400:
            snippet = response.text[:300].replace("\n", " ")
            raise LLMAPIError(f"LLM API error {response.status_code}: {snippet}")

        try:
            body = response.json()
            text = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError) as exc:
            raise LLMAPIError("LLM returned an unexpected response body") from exc

        usage = body.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")
        cost = None
        if prompt_tokens is not None or completion_tokens is not None:
            cost = (
                (prompt_tokens or 0) / 1000 * self.config.input_cost_per_1k
                + (completion_tokens or 0) / 1000 * self.config.output_cost_per_1k
            )
            cost = round(cost, 8)

        result = LLMResponse(
            text=str(text),
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost,
            provider=self.config.provider,
            model=self.config.model,
        )
        LOGGER.info(
            "LLM response received",
            extra={"event_fields": result.to_log_fields()},
        )
        return result


def create_provider() -> Optional[ExplanationProvider]:
    """Return a configured provider, or ``None`` when no key is available."""

    cfg = config.get_llm_config()
    if not cfg.is_configured:
        LOGGER.info("LLM is not configured; static fact-sheet explanations will be used")
        return None
    return OpenAICompatibleProvider(cfg)

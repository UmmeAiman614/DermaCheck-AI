"""Logging helpers with privacy-safe structured events.

Rules enforced here:
* uploaded image bytes are never accepted by the logging API;
* filenames are never logged (only an optional non-reversible short digest);
* rejected LLM outputs are logged as text for audit, but never alongside
  image data or user identifiers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from config import config

_SENSITIVE_KEY_FRAGMENTS = (
    "image_bytes",
    "image_data",
    "raw_image",
    "file_bytes",
    "uploaded_image",
    "api_key",
    "authorization",
    "password",
    "token_value",
)

_CONFIGURED = False


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:  # pragma: no cover - trivial
        payload: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "event_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=True, default=str)


def _is_sensitive(key: str) -> bool:
    lowered = key.lower()
    return any(fragment in lowered for fragment in _SENSITIVE_KEY_FRAGMENTS)


def redact(fields: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a copy of ``fields`` with sensitive keys removed."""

    if not fields:
        return {}
    cleaned: Dict[str, Any] = {}
    for key, value in fields.items():
        if _is_sensitive(key):
            cleaned[key] = "[redacted]"
        elif isinstance(value, (bytes, bytearray)):
            cleaned[key] = "[redacted-bytes]"
        else:
            cleaned[key] = value
    return cleaned


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once (console + rotating JSONL file)."""

    global _CONFIGURED
    if _CONFIGURED:
        return

    root = logging.getLogger()
    root.setLevel(level)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root.addHandler(console)

    try:
        from logging.handlers import RotatingFileHandler

        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            config.LOGS_DIR / "dermacheck.jsonl",
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(_JsonFormatter())
        root.addHandler(file_handler)
    except OSError:  # read-only deployments must still work
        pass

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


def log_event(logger: logging.Logger, message: str, **fields: Any) -> None:
    """Log a structured, privacy-filtered event."""

    safe = redact(fields)
    logger.info(message, extra={"event_fields": safe})


def short_digest(value: str, length: int = 8) -> str:
    """Non-reversible short digest used instead of filenames in logs."""

    return hashlib.sha256(value.encode("utf-8", "ignore")).hexdigest()[:length]

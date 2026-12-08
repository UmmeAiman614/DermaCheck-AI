"""Privacy-by-design helpers.

The application keeps uploads in memory only.  These helpers exist so that the
privacy properties are testable:

* :func:`scrub_filename` removes the original filename from anything logged;
* :func:`contains_image_data` checks that a request payload contains no image
  bytes/base64 image data;
* :func:`clear_session_state` removes transient upload/result state.
"""

from __future__ import annotations

import base64
import re
from typing import Any, Dict, Iterable, Optional

from src.utils.logging_config import short_digest

TRANSIENT_SESSION_KEYS = (
    "uploaded_image",
    "uploaded_bytes",
    "uploaded_name",
    "last_analysis",
    "analysis_error",
    "analyse_anyway",
)

_PRIVACY_STATEMENT = """
**How your image is handled**

- The image is processed transiently in memory so the model can analyse it.
- DermaCheck AI does not intentionally save your image to disk, log image
  contents, or store it in a database.
- Uploaded images are never sent to the LLM. Only the predicted category, the
  model score and approved fact-sheet text are sent.
- No account is required and no personal profile is created.
- This project cannot control the logging or retention policies of the hosting
  platform or of an external LLM provider. Please read their policies before
  uploading sensitive material, and do not upload images that identify you.
"""


def privacy_statement() -> str:
    return _PRIVACY_STATEMENT.strip()


def scrub_filename(filename: Optional[str]) -> str:
    """Return a non-identifying digest label instead of the original filename."""

    if not filename:
        return "no-file"
    return f"file-{short_digest(filename)}"


def contains_image_data(payload: Any) -> bool:
    """Return True if a JSON-like payload contains image bytes or data URLs."""

    if isinstance(payload, (bytes, bytearray)):
        return True
    if isinstance(payload, str):
        lowered = payload.lower()
        return (
            "data:image" in lowered
            or "base64," in lowered
            or bool(re.search(r"\.(?:jpg|jpeg|png)\b", lowered))
        )
    if isinstance(payload, dict):
        return any(
            contains_image_data(key) or contains_image_data(value)
            for key, value in payload.items()
        )
    if isinstance(payload, (list, tuple, set)):
        return any(contains_image_data(item) for item in payload)
    return False


def build_llm_payload_audit(messages: Iterable[Dict[str, str]], category: str, score: float) -> Dict[str, Any]:
    """Small audit structure used by tests to prove no image data is sent."""

    return {
        "category": category,
        "model_score": score,
        "messages": list(messages),
    }


def assert_no_image_data(payload: Any) -> None:
    if contains_image_data(payload):
        raise AssertionError("Privacy violation: image data found in LLM payload")


def clear_session_state(state: Dict[str, Any]) -> None:
    """Clear transient upload/result keys from Streamlit session state."""

    for key in TRANSIENT_SESSION_KEYS:
        state.pop(key, None)


def encode_bytes_for_debug(data: bytes) -> str:  # pragma: no cover - never used in app
    """Explicitly discouraged helper retained only to make policy obvious."""

    raise RuntimeError(
        "Encoding image bytes is disabled: DermaCheck AI never transmits or logs "
        "uploaded image content."
    )

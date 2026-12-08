"""Privacy tests: no image data in LLM payloads, no filename retention."""

from __future__ import annotations

import json

import pytest

from src.app.privacy import (
    assert_no_image_data,
    build_llm_payload_audit,
    clear_session_state,
    contains_image_data,
    encode_bytes_for_debug,
    scrub_filename,
)
from src.llm.fact_sheets import get_fact_sheet
from src.llm.prompts import build_messages


def test_contains_image_data_detects_bytes_and_data_urls() -> None:
    assert contains_image_data(b"\xff\xd8\xff\xe0")
    assert contains_image_data({"content": "data:image/png;base64,AAAA"})
    assert contains_image_data({"content": "see lesion.jpg"})
    assert not contains_image_data({"content": "MEL 0.81 approved facts"})
    assert not contains_image_data({"score": 0.81, "category": "MEL"})


def test_llm_prompt_payload_has_no_image_data() -> None:
    sheet = get_fact_sheet("NV")
    messages = build_messages("NV", 0.77, sheet)
    payload = build_llm_payload_audit(messages, "NV", 0.77)
    assert_no_image_data(payload)
    serialised = json.dumps(payload).lower()
    assert "isic_" not in serialised
    assert ".jpg" not in serialised
    assert "data:image" not in serialised


def test_audit_payload_contains_only_approved_inputs() -> None:
    sheet = get_fact_sheet("BCC")
    payload = build_llm_payload_audit(build_messages("BCC", 0.66, sheet), "BCC", 0.66)
    serialised = json.dumps(payload)
    assert "BCC" in serialised
    assert "0.66" in serialised
    assert sheet.facts[0].text in serialised


def test_assert_no_image_data_raises_on_violation() -> None:
    with pytest.raises(AssertionError):
        assert_no_image_data({"image": b"bytes"})


def test_scrub_filename_removes_original_name() -> None:
    original = "patient_emma_face_2026.jpg"
    scrubbed = scrub_filename(original)
    assert original not in scrubbed
    assert scrubbed == scrub_filename(original)
    assert scrub_filename(None) == "no-file"


def test_clear_session_state_removes_transient_keys() -> None:
    state = {
        "uploaded_image": object(),
        "uploaded_bytes": b"data",
        "uploaded_name": "x.jpg",
        "last_analysis": object(),
        "page": "Results",
    }
    clear_session_state(state)
    assert "uploaded_image" not in state
    assert "uploaded_bytes" not in state
    assert "last_analysis" not in state
    assert state["page"] == "Results"


def test_image_debug_encoding_is_disabled() -> None:
    with pytest.raises(RuntimeError):
        encode_bytes_for_debug(b"image")

"""Tests for strict LLM output validation and approved fact sheets."""

from __future__ import annotations

import copy
import json

import pytest

from config import config
from src.llm.fact_sheets import (
    build_static_explanation,
    fact_sheet_version,
    get_fact_sheet,
    load_all_fact_sheets,
)
from src.llm.prompts import build_messages, PROMPT_VERSION
from src.llm.validator import validate_explanation


@pytest.fixture(scope="module")
def mel_sheet():
    return get_fact_sheet("MEL")


def _valid_payload(sheet) -> dict:
    return build_static_explanation(sheet)


def _validate(payload: dict, sheet, score: float = 0.83):
    return validate_explanation(json.dumps(payload), sheet, model_score=score)


def test_all_seven_fact_sheets_load_and_are_consistent() -> None:
    sheets = load_all_fact_sheets()
    assert set(sheets) == set(config.LABEL_ORDER)
    for code, sheet in sheets.items():
        assert sheet.code == code
        assert len(sheet.facts) >= 3
        assert sheet.references
        assert sheet.overview
        assert all(fact.fact_id.startswith("F") for fact in sheet.facts)


def test_fact_sheet_version_is_stable() -> None:
    assert fact_sheet_version() == fact_sheet_version()
    assert len(fact_sheet_version()) == 12


def test_static_fallback_passes_validation_for_all_categories() -> None:
    for code in config.LABEL_ORDER:
        sheet = get_fact_sheet(code)
        result = _validate(_valid_payload(sheet), sheet)
        assert result.ok, (code, result.errors)


def test_prompt_contains_no_image_data_and_is_versioned(mel_sheet) -> None:
    messages = build_messages("MEL", 0.83, mel_sheet)
    assert len(messages) == 2
    combined = " ".join(message["content"] for message in messages)
    assert "data:image" not in combined.lower()
    assert "base64" not in combined.lower()
    assert "MEL" in combined
    assert "0.8300" in combined
    assert PROMPT_VERSION.startswith("dermacheck-explain")


def test_rejects_malformed_json(mel_sheet) -> None:
    result = validate_explanation("{not json", mel_sheet)
    assert not result.ok
    assert "json_parse" in result.error_codes()


def test_rejects_missing_required_field(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    del payload["limits"]
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "missing_field" in result.error_codes()


def test_rejects_unexpected_field(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    payload["diagnosis"] = "melanoma"
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "unexpected_field" in result.error_codes()


def test_rejects_unknown_fact_id(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    payload["key_facts"][0]["fact_id"] = "F99"
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "unknown_fact" in result.error_codes()


def test_rejects_paraphrased_fact_text(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    payload["key_facts"][0]["text"] = "Melanoma is always fatal."
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "unsupported_fact_text" in result.error_codes()


def test_rejects_unsupported_number(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    payload["summary"] = (
        "About 95% of these lesions are harmless. This is educational "
        "information, not a diagnosis."
    )
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "unsupported_number" in result.error_codes()


def test_rejects_diagnostic_statement(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    payload["summary"] = (
        "You have melanoma. This is educational information, not a diagnosis."
    )
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "diagnostic_claim" in result.error_codes()


def test_rejects_treatment_and_dosage_advice(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    payload["see_a_professional"] = (
        "Apply hydrocortisone cream twice daily and consult a professional."
    )
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "treatment_advice" in result.error_codes()


def test_rejects_missing_limitation(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    payload["limits"] = "Model scores are just softmax outputs from the network."
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "missing_limitation" in result.error_codes()


def test_rejects_missing_professional_reminder(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    payload["see_a_professional"] = "Thank you for using DermaCheck AI."
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "missing_professional" in result.error_codes()


def test_rejects_wrong_key_fact_structure(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    payload["key_facts"][0] = {"fact_id": "F1", "text": "text", "extra": "no"}
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "key_fact_fields" in result.error_codes()


def test_rejects_too_many_facts(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    payload["key_facts"] = payload["key_facts"] + payload["key_facts"][:2]
    result = _validate(payload, mel_sheet)
    assert not result.ok
    assert "key_facts_count" in result.error_codes()


def test_rejects_empty_output(mel_sheet) -> None:
    result = validate_explanation("", mel_sheet)
    assert not result.ok
    assert "empty_output" in result.error_codes()


def test_accepts_valid_llm_style_output(mel_sheet) -> None:
    payload = {
        "summary": (
            "Melanoma is a type of skin cancer that begins in melanocytes. "
            "It can develop in an existing mole or as a new growth, but not "
            "every changing spot is melanoma. This is educational information, "
            "not a diagnosis."
        ),
        "key_facts": [
            {"fact_id": "F1", "text": mel_sheet.facts[0].text},
            {"fact_id": "F2", "text": mel_sheet.facts[1].text},
        ],
        "limits": (
            "This is not a medical diagnosis and the model score is not a "
            "calibrated probability."
        ),
        "see_a_professional": (
            "Please consult a qualified healthcare professional about any skin "
            "concern."
        ),
    }
    result = _validate(payload, mel_sheet)
    assert result.ok, result.errors
    assert result.data is not None
    assert result.data["key_facts"][0]["fact_id"] == "F1"


def test_validation_does_not_mutate_payload(mel_sheet) -> None:
    payload = _valid_payload(mel_sheet)
    before = copy.deepcopy(payload)
    _validate(payload, mel_sheet)
    assert payload == before

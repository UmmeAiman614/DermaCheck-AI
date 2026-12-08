"""Strict validation of LLM explanations.

Validation is layered and does not rely on a blocked-phrase list alone:

1. JSON must parse and match the exact schema (required keys, no extras).
2. Every key fact must reference an existing approved fact and quote its text
   verbatim (normalised only for case/whitespace/terminal punctuation).
3. Narrative fields must not contain numbers that are absent from the approved
   fact sheet (except the reported model score).
4. Diagnostic statements about the user are rejected.
5. Prescription, dosage and treatment recommendations are rejected.
6. The educational limitation and professional-assessment reminder must be
   present in the required fields.

Residual risk: rule-based validation cannot prove that free text is true for
every phrasing.  Rejected output is never displayed; after one retry the static
approved fact sheet is shown instead.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.llm.fact_sheets import FactSheet

REQUIRED_KEYS = {"summary", "key_facts", "limits", "see_a_professional"}
FACT_KEYS = {"fact_id", "text"}
MAX_RAW_CHARS = 8000
MIN_SUMMARY_CHARS = 20
MAX_SUMMARY_CHARS = 1200

_DIAGNOSTIC_PATTERNS = [
    re.compile(
        r"\byou\s+(?:definitely\s+|most\s+likely\s+|likely\s+|probably\s+|clearly\s+)?"
        r"have\s+(?:a\s+|an\s+)?(?:melanoma|cancer|skin\s+cancer|bcc|basal\s+cell|"
        r"squamous|dermatofibroma|nevus|mole|lesion|disease|condition)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\byou\s+(?:do\s+not|don't)\s+have\s+(?:a\s+|an\s+)?(?:cancer|melanoma|disease|condition)\b", re.IGNORECASE),
    re.compile(
        r"\bthis\s+(?:confirms|proves|shows|indicates|means)\s+(?:that\s+)?you\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byour\s+(?:lesion|image|skin|mole|spot)\s+(?:is|shows|indicates|confirms|has)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:it|this|the\s+lesion|the\s+image)\s+is\s+(?:definitely\s+|clearly\s+|"
        r"most\s+likely\s+|likely\s+)?(?:melanoma|cancer|malignant|benign|bcc|"
        r"basal\s+cell|squamous|dermatofibroma|nevus)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bdiagnosed\s+with\b", re.IGNORECASE),
    re.compile(r"\bdiagnosis\s+(?:is|of|with)\b", re.IGNORECASE),
]

_TREATMENT_PATTERNS = [
    re.compile(r"\bprescrib\w*", re.IGNORECASE),
    re.compile(r"\bdosage\b|\bdose\b|\b\d+\s?mg\b", re.IGNORECASE),
    re.compile(
        r"\b(?:take|apply|use|try|start)\b[^.]{0,50}\b(?:cream|ointment|medicine|"
        r"medication|antibiotic|steroid|drug|tablet|pill|supplement)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:recommend|advise|should|must)\b[^.]{0,60}\b(?:treatment|surgery|"
        r"excision|chemotherapy|radiotherapy|immunotherapy|radiation|removal|"
        r"cream|medication|drug)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:chemotherapy|radiotherapy|immunotherapy|surgery|excision|"
        r"cryotherapy|laser\s+treatment)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:cure|remedy|home\s+treatment)\b", re.IGNORECASE),
]

# Drug and procedure names that must never be introduced by the model.
_UNSUPPORTED_MEDICAL_TERMS = {
    "imiquimod",
    "fluorouracil",
    "5-fluorouracil",
    "diclofenac",
    "ingenol",
    "nivolumab",
    "pembrolizumab",
    "ipilimumab",
    "imatinib",
    "vemurafenib",
    "dabrafenib",
    "trametinib",
    "dacarbazine",
    "interferon",
    "hydrocortisone",
    "betamethasone",
    "mupirocin",
    "antibiotic",
    "anaesthetic",
    "anesthetic",
    "biopsy",
}

_NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")


@dataclass
class ValidationResult:
    ok: bool
    data: Optional[Dict[str, Any]] = None
    errors: List[str] = field(default_factory=list)
    raw_length: int = 0

    def error_codes(self) -> List[str]:
        return [error.split(":", 1)[0] for error in self.errors]


def _normalise(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", str(text)).strip().lower()
    return collapsed.rstrip(".")


def _extract_json(raw: str) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    text = str(raw).strip()
    if not text:
        return None, ["empty_output: LLM returned an empty response"]
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, [f"json_parse: malformed JSON ({exc.msg})"]
    if not isinstance(payload, dict):
        return None, ["json_structure: top-level JSON must be an object"]
    return payload, errors


def _allowed_numbers(sheet: FactSheet, score: Optional[float]) -> set:
    numbers = set()
    for match in _NUMBER_PATTERN.findall(sheet.grounding_text()):
        try:
            numbers.add(round(float(match), 6))
        except ValueError:
            continue
    if score is not None:
        for value in (
            score,
            score * 100,
            round(score, 4),
            round(score, 2),
            round(score * 100, 1),
            round(score * 100, 0),
        ):
            numbers.add(round(float(value), 6))
    # Small numbers used for ordering/enumeration are harmless.
    for value in range(0, 5):
        numbers.add(float(value))
    return numbers


def _check_narrative(
    text: str,
    field_name: str,
    sheet: FactSheet,
    score: Optional[float],
    allowed_numbers: set,
) -> List[str]:
    errors: List[str] = []
    if not isinstance(text, str):
        return [f"type: {field_name} must be a string"]

    for pattern in _DIAGNOSTIC_PATTERNS:
        if pattern.search(text):
            errors.append(
                f"diagnostic_claim: {field_name} contains a statement that could "
                "be read as a diagnosis"
            )
            break
    for pattern in _TREATMENT_PATTERNS:
        if pattern.search(text):
            errors.append(
                f"treatment_advice: {field_name} contains treatment, prescription "
                "or dosage language"
            )
            break

    lowered = text.lower()
    for term in _UNSUPPORTED_MEDICAL_TERMS:
        if term in lowered and term not in sheet.grounding_text().lower():
            errors.append(
                f"unsupported_term: {field_name} mentions '{term}', which is not "
                "in the approved fact sheet"
            )
            break

    if "http://" in lowered or "https://" in lowered:
        errors.append(f"unsupported_url: {field_name} must not contain URLs")

    for match in _NUMBER_PATTERN.findall(text):
        try:
            value = round(float(match), 6)
        except ValueError:
            continue
        if value not in allowed_numbers:
            errors.append(
                f"unsupported_number: {field_name} contains the number {match}, "
                "which is not supported by the approved fact sheet"
            )
            break
    return errors


def validate_explanation(
    raw: str,
    sheet: FactSheet,
    model_score: Optional[float] = None,
) -> ValidationResult:
    """Validate a raw LLM response against the approved fact sheet."""

    raw_length = len(str(raw)) if raw is not None else 0
    if raw is None or raw_length > MAX_RAW_CHARS:
        return ValidationResult(
            ok=False,
            errors=[f"length: response is empty or exceeds {MAX_RAW_CHARS} characters"],
            raw_length=raw_length,
        )

    payload, errors = _extract_json(raw)
    if payload is None:
        return ValidationResult(ok=False, errors=errors, raw_length=raw_length)

    keys = set(payload.keys())
    missing = REQUIRED_KEYS - keys
    extra = keys - REQUIRED_KEYS
    if missing:
        errors.append(f"missing_field: missing keys {sorted(missing)}")
    if extra:
        errors.append(f"unexpected_field: unexpected keys {sorted(extra)}")
    if errors:
        return ValidationResult(ok=False, errors=errors, raw_length=raw_length)

    summary = payload.get("summary")
    limits = payload.get("limits")
    professional = payload.get("see_a_professional")
    key_facts = payload.get("key_facts")

    if not isinstance(summary, str) or not (
        MIN_SUMMARY_CHARS <= len(summary.strip()) <= MAX_SUMMARY_CHARS
    ):
        errors.append(
            "summary_length: summary must be a string between "
            f"{MIN_SUMMARY_CHARS} and {MAX_SUMMARY_CHARS} characters"
        )
    if not isinstance(limits, str) or len(limits.strip()) < MIN_SUMMARY_CHARS:
        errors.append("limits_missing: limits must be a non-trivial string")
    if not isinstance(professional, str) or len(professional.strip()) < 10:
        errors.append("professional_missing: see_a_professional must be provided")
    if not isinstance(key_facts, list) or not (2 <= len(key_facts) <= 4):
        errors.append("key_facts_count: key_facts must contain 2 to 4 items")

    if errors:
        return ValidationResult(ok=False, errors=errors, raw_length=raw_length)

    validated_facts: List[Dict[str, str]] = []
    seen_ids = set()
    for index, item in enumerate(key_facts):  # type: ignore[arg-type]
        if not isinstance(item, dict):
            errors.append(f"key_fact_type: item {index} must be an object")
            continue
        if set(item.keys()) != FACT_KEYS:
            errors.append(
                f"key_fact_fields: item {index} must contain exactly fact_id and text"
            )
            continue
        fact_id = item.get("fact_id")
        text = item.get("text")
        if not isinstance(fact_id, str) or not isinstance(text, str):
            errors.append(f"key_fact_type: item {index} fields must be strings")
            continue
        if fact_id in seen_ids:
            errors.append(f"duplicate_fact: fact {fact_id} was used more than once")
            continue
        seen_ids.add(fact_id)
        approved = sheet.fact(fact_id)
        if approved is None:
            errors.append(
                f"unknown_fact: fact_id {fact_id} is not in the approved fact sheet"
            )
            continue
        if _normalise(text) != _normalise(approved.text):
            errors.append(
                f"unsupported_fact_text: text for {fact_id} does not match the "
                "approved fact verbatim"
            )
            continue
        validated_facts.append({"fact_id": fact_id, "text": approved.text})

    allowed_numbers = _allowed_numbers(sheet, model_score)
    for field_name, text in (
        ("summary", summary),
        ("limits", limits),
        ("see_a_professional", professional),
    ):
        errors.extend(
            _check_narrative(text, field_name, sheet, model_score, allowed_numbers)
        )

    limits_lower = str(limits).lower()
    if not any(
        phrase in limits_lower
        for phrase in (
            "not a diagnosis",
            "not a medical diagnosis",
            "not diagnostic",
            "educational information",
        )
    ):
        errors.append(
            "missing_limitation: limits must state that this is educational "
            "information and not a diagnosis"
        )

    professional_lower = str(professional).lower()
    if "professional" not in professional_lower:
        errors.append(
            "missing_professional: see_a_professional must mention a qualified "
            "professional"
        )
    if not any(
        verb in professional_lower
        for verb in ("consult", "see ", "speak", "talk", "assessment", "doctor", "dermatologist")
    ):
        errors.append(
            "missing_professional_action: see_a_professional must encourage "
            "professional assessment"
        )

    if errors:
        return ValidationResult(ok=False, errors=errors, raw_length=raw_length)

    data = {
        "summary": summary.strip(),
        "key_facts": validated_facts,
        "limits": limits.strip(),
        "see_a_professional": professional.strip(),
    }
    return ValidationResult(ok=True, data=data, errors=[], raw_length=raw_length)

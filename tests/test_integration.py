"""Integration tests: validation → inference → uncertainty → explanation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from config import config
from src.app.image_validator import ImageValidationResult, validate_upload
from src.app.inference_service import AnalysisResult, InferenceService
from src.app.privacy import contains_image_data
from src.llm.fact_sheets import build_static_explanation, get_fact_sheet
from src.llm.fallback import ExplanationService
from src.llm.provider import LLMResponse
from src.model.predict import DermaCheckPredictor, ModelUnavailable
from tests.conftest import image_bytes


class FakePredictor:
    """Deterministic predictor for pipeline tests (clearly not a real model)."""

    def __init__(self, label: str = "NV", score: float = 0.86, tau: float = 0.5):
        self.label = label
        self.score = score
        self.tau = tau

    def predict_image(self, image):
        probabilities = {
            code: (1.0 - self.score) / (config.NUM_CLASSES - 1)
            for code in config.LABEL_ORDER
        }
        probabilities[self.label] = self.score
        ordered = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
        return {
            "label": self.label,
            "name": config.LABEL_INFO[self.label]["name"],
            "score": self.score,
            "tau": self.tau,
            "tau_source": "validated",
            "is_uncertain": self.score < self.tau,
            "top3": [
                {
                    "label": code,
                    "name": config.LABEL_INFO[code]["name"],
                    "score": value,
                }
                for code, value in ordered[:3]
            ],
            "all_scores": probabilities,
        }


class UnavailableProvider:
    is_available = False

    def complete(self, messages):  # pragma: no cover
        raise AssertionError("not called")


class CapturingProvider:
    is_available = True

    def __init__(self, category: str):
        self.category = category
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        text = json.dumps(build_static_explanation(get_fact_sheet(self.category)))
        return LLMResponse(text=text, latency_ms=9.0, provider="fake", model="fake")


def _validation(image: Image.Image | None = None) -> ImageValidationResult:
    image = image or Image.fromarray(
        np.random.default_rng(2).integers(30, 220, size=(224, 224, 3), dtype=np.uint8)
    )
    return ImageValidationResult(
        ok=True,
        code="ok",
        message="Image validated successfully.",
        image=image,
        width=image.width,
        height=image.height,
        plausibility="plausible",
    )


def test_confident_analysis_uses_static_fallback_without_api() -> None:
    service = InferenceService(
        FakePredictor("NV", 0.86), ExplanationService(provider=UnavailableProvider())
    )
    result = service.analyse(_validation())
    assert isinstance(result, AnalysisResult)
    assert result.category == "NV"
    assert result.is_uncertain is False
    assert result.explanation is not None
    assert result.explanation.source == "static_fallback"
    assert result.fact_sheet is not None
    assert {"inference_ms", "explanation_ms", "total_ms"} <= set(result.timings)


def test_uncertain_analysis_has_no_category_explanation() -> None:
    service = InferenceService(
        FakePredictor("MEL", 0.31, tau=0.6),
        ExplanationService(provider=UnavailableProvider()),
    )
    result = service.analyse(_validation())
    assert result.is_uncertain is True
    assert result.explanation is None
    assert result.fact_sheet is None
    assert result.uncertain_message
    assert "professional" in result.uncertain_message.lower()
    assert result.explanation_source == "none"


def test_pipeline_sends_no_image_data_to_llm() -> None:
    provider = CapturingProvider("BCC")
    service = InferenceService(
        FakePredictor("BCC", 0.79), ExplanationService(provider=provider)
    )
    result = service.analyse(_validation())
    assert result.explanation is not None
    assert result.explanation.source == "llm"
    assert provider.calls
    payload = {"messages": provider.calls[0]}
    assert not contains_image_data(payload)
    serialised = json.dumps(payload).lower()
    assert "data:image" not in serialised
    assert ".jpg" not in serialised
    assert "isic_" not in serialised


def test_llm_output_is_validated_in_the_pipeline() -> None:
    provider = CapturingProvider("AKIEC")
    result = InferenceService(
        FakePredictor("AKIEC", 0.7), ExplanationService(provider=provider)
    ).analyse(_validation())
    assert result.explanation is not None
    assert result.explanation.validated is True
    assert set(result.explanation.explanation) == {
        "summary",
        "key_facts",
        "limits",
        "see_a_professional",
    }


def test_missing_model_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailable, match="Trained model not found"):
        DermaCheckPredictor(model_path=tmp_path / "missing.keras")


def test_all_valid_uploads_produce_a_valid_label() -> None:
    service = InferenceService(
        FakePredictor("VASC", 0.9), ExplanationService(provider=UnavailableProvider())
    )
    for index in range(10):
        validation = validate_upload(
            f"image_{index}.jpg",
            image_bytes(color=(80 + index, 55, 45)),
            "image/jpeg",
        )
        assert validation.ok
        result = service.analyse(validation)
        assert result.category in config.LABEL_ORDER


def test_real_model_predicts_valid_label_if_available() -> None:
    if not config.MODEL_PATH.exists():
        pytest.skip("Trained model not available in this environment")
    predictor = DermaCheckPredictor(model_path=config.MODEL_PATH)
    image = Image.fromarray(
        np.random.default_rng(3).integers(20, 230, size=(224, 224, 3), dtype=np.uint8)
    )
    result = predictor.predict_image(image)
    assert result["label"] in config.LABEL_ORDER
    assert 0.0 <= float(result["score"]) <= 1.0
    assert len(result["top3"]) == 3


def test_analysis_result_summary_is_json_safe() -> None:
    service = InferenceService(
        FakePredictor("DF", 0.72), ExplanationService(provider=UnavailableProvider())
    )
    result = service.analyse(_validation())
    payload = json.dumps(result.to_summary())
    assert "DF" in payload
    assert result.to_summary()["timings_ms"]

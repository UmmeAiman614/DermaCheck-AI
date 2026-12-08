"""End-to-end analysis orchestration used by the Streamlit app.

Flow: validated image → real CNN prediction → uncertainty check →
(if confident) validated LLM explanation or static fallback → result.

Timings are measured server-side for the performance report.  The image object
is only used for inference; it is never forwarded to the explanation service.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from config import config
from src.app.image_validator import ImageValidationResult
from src.llm.fact_sheets import get_fact_sheet
from src.llm.fallback import ExplanationResult, ExplanationService
from src.model.predict import DermaCheckPredictor
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.inference")

UNCERTAIN_MESSAGE = (
    "The model's top score is below the configured uncertainty threshold (τ), "
    "so it cannot provide a reliable category for this image. No category-specific "
    "explanation is shown. Please consult a qualified healthcare professional "
    "about any skin concern."
)


@dataclass
class AnalysisResult:
    category: str
    category_name: str
    model_score: float
    top3: List[Dict[str, object]]
    is_uncertain: bool
    tau: float
    tau_source: str
    explanation: Optional[ExplanationResult]
    fact_sheet: Optional[Dict[str, object]]
    timings: Dict[str, float]
    uncertain_message: Optional[str] = None
    image_width: int = 0
    image_height: int = 0
    plausibility: str = "unknown"
    plausibility_warnings: List[str] = field(default_factory=list)

    @property
    def explanation_source(self) -> str:
        if self.is_uncertain or self.explanation is None:
            return "none"
        return self.explanation.source

    def to_summary(self) -> Dict[str, object]:
        return {
            "category": self.category,
            "category_name": self.category_name,
            "model_score": round(self.model_score, 4),
            "is_uncertain": self.is_uncertain,
            "tau": self.tau,
            "tau_source": self.tau_source,
            "explanation_source": self.explanation_source,
            "timings_ms": {k: round(v, 1) for k, v in self.timings.items()},
        }


class InferenceService:
    def __init__(
        self,
        predictor: DermaCheckPredictor,
        explanation_service: Optional[ExplanationService] = None,
    ) -> None:
        self.predictor = predictor
        self.explanation_service = explanation_service or ExplanationService()

    def analyse(self, validation: ImageValidationResult) -> AnalysisResult:
        if not validation.ok or validation.image is None:
            raise ValueError("Cannot analyse an invalid image")

        started = time.perf_counter()
        prediction = self.predictor.predict_image(validation.image)
        inference_ms = (time.perf_counter() - started) * 1000

        is_uncertain = bool(prediction["is_uncertain"])
        category = str(prediction["label"])
        score = float(prediction["score"])

        explanation: Optional[ExplanationResult] = None
        fact_sheet: Optional[Dict[str, object]] = None
        explanation_ms = 0.0
        if not is_uncertain:
            explanation_started = time.perf_counter()
            explanation = self.explanation_service.explain(category, score)
            explanation_ms = (time.perf_counter() - explanation_started) * 1000
            fact_sheet = get_fact_sheet(category).to_public_dict()

        total_ms = (time.perf_counter() - started) * 1000
        result = AnalysisResult(
            category=category,
            category_name=str(prediction["name"]),
            model_score=score,
            top3=list(prediction["top3"]),  # type: ignore[arg-type]
            is_uncertain=is_uncertain,
            tau=float(prediction["tau"]),
            tau_source=str(prediction.get("tau_source", "default")),
            explanation=explanation,
            fact_sheet=fact_sheet,
            timings={
                "inference_ms": inference_ms,
                "explanation_ms": explanation_ms,
                "total_ms": total_ms,
            },
            uncertain_message=UNCERTAIN_MESSAGE if is_uncertain else None,
            image_width=validation.width,
            image_height=validation.height,
            plausibility=validation.plausibility,
            plausibility_warnings=list(validation.warnings),
        )
        LOGGER.info(
            "Analysis completed",
            extra={
                "event_fields": {
                    "category": category if not is_uncertain else "uncertain",
                    "model_score": round(score, 4),
                    "uncertain": is_uncertain,
                    "explanation_source": result.explanation_source,
                    "inference_ms": round(inference_ms, 1),
                    "explanation_ms": round(explanation_ms, 1),
                    "total_ms": round(total_ms, 1),
                }
            },
        )
        return result


def create_default_service(
    model_path: Path = config.MODEL_PATH,
) -> InferenceService:
    """Create the real inference service; raises if the model is unavailable."""

    predictor = DermaCheckPredictor(model_path=model_path)
    return InferenceService(predictor)

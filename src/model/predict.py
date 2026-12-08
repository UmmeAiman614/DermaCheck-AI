"""Real model inference (no fabricated predictions).

The Streamlit app loads the trained model once through this module and calls
:meth:`DermaCheckPredictor.predict`.  If no trained model exists the
predictor raises :class:`ModelUnavailable`; the UI then explains how to train
or obtain the model.  It never returns random or hard-coded labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from config import config
from src.model import uncertainty as uncertainty_module
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.predict")


class ModelUnavailable(RuntimeError):
    """Raised when the trained model file cannot be found or loaded."""


class DermaCheckPredictor:
    """Load the frozen model once and serve predictions."""

    def __init__(
        self,
        model_path: Path = config.MODEL_PATH,
        tau: Optional[float] = None,
        tau_source: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise ModelUnavailable(
                f"Trained model not found at {self.model_path}. Train it with "
                "`python scripts/train_model.py` or download the released model "
                "as described in README.md. The application will not invent "
                "predictions without a model."
            )
        try:
            from tensorflow.keras.models import load_model

            from src.model.keras_metrics import MacroF1

            self.model = load_model(
                self.model_path,
                compile=False,
                custom_objects={"MacroF1": MacroF1},
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelUnavailable(
                f"Could not load the model at {self.model_path}: {exc}"
            ) from exc

        if tau is None:
            tau, source = uncertainty_module.load_threshold()
        else:
            source = tau_source or "provided"
        self.tau = float(tau)
        self.tau_source = source
        LOGGER.info(
            "Loaded model %s (tau=%.3f, source=%s)",
            self.model_path.name,
            self.tau,
            self.tau_source,
        )

    def predict_array(self, rgb_array: np.ndarray) -> Dict[str, object]:
        """Predict from an RGB uint8 array (already decoded by the app)."""

        from src.data.preprocessing import preprocess_image_array

        if rgb_array.ndim != 3 or rgb_array.shape[-1] != 3:
            raise ValueError("Expected an RGB image array")
        batch = preprocess_image_array(np.asarray(rgb_array))[None, ...]
        probabilities = self.model.predict(batch, verbose=0)[0]
        result = uncertainty_module.apply_uncertainty(probabilities, self.tau)
        result["tau_source"] = self.tau_source
        result["all_scores"] = {
            code: float(probabilities[i]) for i, code in enumerate(config.LABEL_ORDER)
        }
        return result

    def predict_image(self, image) -> Dict[str, object]:
        """Predict from a PIL image (the Streamlit upload path)."""

        from PIL import Image

        if not isinstance(image, Image.Image):
            raise TypeError("predict_image expects a PIL.Image.Image")
        rgb = image.convert("RGB")
        target = config.IMG_SIZE
        if rgb.size != target:
            rgb = rgb.resize(target, Image.Resampling.BILINEAR)
        return self.predict_array(np.asarray(rgb, dtype=np.uint8))


def predict_batches(model, dataset, num_classes: int = config.NUM_CLASSES) -> np.ndarray:
    """Run inference over a batched tf.data dataset and return probabilities."""

    probabilities = model.predict(dataset, verbose=0)
    if probabilities.shape[-1] != num_classes:
        raise ValueError("Unexpected model output shape")
    return probabilities

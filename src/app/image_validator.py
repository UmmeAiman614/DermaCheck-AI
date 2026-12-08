"""Upload validation for the Streamlit application.

The validator checks the real file signature, decodes the image with Pillow and
applies size/dimension limits.  It never trusts the browser-provided filename
or MIME type alone.

A conservative *plausibility heuristic* flags blank pages and images that do
not look dermatoscopic.  This is explicitly **not** an out-of-distribution
detector and cannot guarantee that non-lesion images are rejected.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import config
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.image_validation")

JPEG_SIGNATURES = (b"\xff\xd8\xff",)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_PIXELS = 40_000_000


@dataclass
class ImageValidationResult:
    ok: bool
    code: str
    message: str
    image: Optional[Image.Image] = None
    width: int = 0
    height: int = 0
    declared_type: Optional[str] = None
    plausibility: str = "unknown"
    warnings: List[str] = field(default_factory=list)

    @property
    def is_plausible(self) -> bool:
        return self.plausibility == "plausible"


def _has_valid_signature(data: bytes) -> Optional[str]:
    if data.startswith(PNG_SIGNATURE):
        return "png"
    if any(data.startswith(signature) for signature in JPEG_SIGNATURES):
        return "jpeg"
    return None


def _plausibility_assessment(image: Image.Image) -> tuple[str, List[str]]:
    """Heuristic screen for obviously unsuitable images (not OOD detection)."""

    working = image.convert("RGB").copy()
    # Keep detail: a hard downscale would average away texture and make noisy
    # non-lesion images look uniform. 512 px is enough for these statistics.
    working.thumbnail((512, 512), Image.Resampling.BILINEAR)
    array = np.asarray(working, dtype=np.float32)
    gray = array.mean(axis=2)
    warnings: List[str] = []

    if float(gray.std()) < config.MIN_IMAGE_STD:
        return "blank", ["The image is almost a single uniform colour."]

    near_white = float((array > 245).all(axis=2).mean())
    near_black = float((array < 10).all(axis=2).mean())
    if near_white > 0.45 or near_black > 0.45:
        warnings.append(
            "A large uniform white or black area is unusual for a dermatoscopic "
            "image and may indicate a screenshot or document."
        )

    height, width = array.shape[:2]
    aspect = max(width, height) / max(min(width, height), 1)
    if aspect > 2.2:
        warnings.append(
            "The image has an unusually elongated shape for a dermatoscopic image."
        )

    green = (
        (array[:, :, 1] > array[:, :, 0] + 12)
        & (array[:, :, 1] > array[:, :, 2] + 12)
    )
    if float(green.mean()) > 0.35:
        warnings.append(
            "Large green areas suggest a landscape or outdoor photograph rather "
            "than a dermatoscopic image."
        )

    saturation = float(
        (array.max(axis=2) - array.min(axis=2)).mean()
    )
    if saturation < 6.0 and near_white < 0.2:
        warnings.append(
            "The image has very little colour variation, which is unusual for a "
            "skin lesion image."
        )

    return ("uncertain" if warnings else "plausible"), warnings


def validate_upload(
    filename: Optional[str],
    data: Optional[bytes],
    declared_type: Optional[str] = None,
    max_bytes: int = config.MAX_UPLOAD_BYTES,
    min_side: int = config.MIN_IMAGE_SIDE,
) -> ImageValidationResult:
    """Validate an uploaded file and return a decoded RGB image on success."""

    if data is None or len(data) == 0:
        return ImageValidationResult(
            ok=False,
            code="no_image",
            message="No image uploaded. Please choose a JPG or PNG file.",
        )

    if not filename:
        return ImageValidationResult(
            ok=False,
            code="no_filename",
            message="The uploaded file has no filename and cannot be validated.",
        )

    suffix = Path(filename).suffix.lower()
    if suffix not in config.ALLOWED_EXTENSIONS:
        return ImageValidationResult(
            ok=False,
            code="unsupported_format",
            message=(
                f"Unsupported file format '{suffix or 'unknown'}'. Please upload "
                "a JPG, JPEG or PNG image."
            ),
            declared_type=declared_type,
        )

    if declared_type and declared_type not in config.ALLOWED_MIME_TYPES:
        # A missing or generic browser type is tolerated, but a clearly wrong
        # media type is a strong signal of an invalid upload.
        if declared_type not in ("application/octet-stream", ""):
            return ImageValidationResult(
                ok=False,
                code="unsupported_format",
                message=(
                    f"The browser reported an unsupported content type "
                    f"({declared_type}). Please upload a JPG or PNG image."
                ),
                declared_type=declared_type,
            )

    if len(data) > max_bytes:
        return ImageValidationResult(
            ok=False,
            code="file_too_large",
            message=(
                f"The file is {len(data) / (1024 * 1024):.1f} MB. The maximum "
                f"allowed size is {max_bytes / (1024 * 1024):.0f} MB."
            ),
            declared_type=declared_type,
        )

    signature = _has_valid_signature(data)
    if signature is None:
        return ImageValidationResult(
            ok=False,
            code="invalid_signature",
            message=(
                "The file content does not match a real JPEG or PNG image, even "
                "if the filename suggests one. Please upload an unmodified image."
            ),
            declared_type=declared_type,
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(data)) as opened:
                opened = ImageOps.exif_transpose(opened)
                width, height = opened.size
                if width * height > MAX_PIXELS:
                    return ImageValidationResult(
                        ok=False,
                        code="image_too_large",
                        message=(
                            "The image resolution is too large to process safely. "
                            "Please upload a smaller image."
                        ),
                        declared_type=declared_type,
                    )
                image = opened.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        LOGGER.info("Rejected corrupted upload: %s", type(exc).__name__)
        return ImageValidationResult(
            ok=False,
            code="corrupted_image",
            message=(
                "The image is corrupted or truncated and could not be decoded. "
                "Please try another file."
            ),
            declared_type=declared_type,
        )
    except Image.DecompressionBombError:
        return ImageValidationResult(
            ok=False,
            code="image_too_large",
            message="The image is too large to process safely.",
            declared_type=declared_type,
        )

    if min(width, height) < min_side:
        return ImageValidationResult(
            ok=False,
            code="too_small",
            message=(
                f"The image is {width}×{height} px. The minimum supported edge is "
                f"{min_side} px. Please upload a higher-resolution image."
            ),
            width=width,
            height=height,
            declared_type=declared_type,
        )

    plausibility, warnings_list = _plausibility_assessment(image)
    if plausibility == "blank":
        return ImageValidationResult(
            ok=False,
            code="blank_image",
            message=(
                "The image appears to be blank or almost uniform. Please upload a "
                "dermatoscopic skin lesion image."
            ),
            width=width,
            height=height,
            declared_type=declared_type,
            plausibility=plausibility,
            warnings=warnings_list,
        )

    message = "Image validated successfully."
    if plausibility == "uncertain":
        message = (
            "The image decoded successfully, but it does not look like a typical "
            "dermatoscopic image. You may continue, but the result may not be "
            "meaningful."
        )

    return ImageValidationResult(
        ok=True,
        code="ok",
        message=message,
        image=image,
        width=width,
        height=height,
        declared_type=declared_type,
        plausibility=plausibility,
        warnings=warnings_list,
    )

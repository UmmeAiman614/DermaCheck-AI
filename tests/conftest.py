"""Shared pytest fixtures and project path setup."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config  # noqa: E402


def image_bytes(
    size: tuple[int, int] = (320, 240),
    color: tuple[int, int, int] = (140, 90, 80),
    fmt: str = "JPEG",
    add_shape: bool = True,
) -> bytes:
    """Create a synthetic, non-blank test image (never used as training data)."""

    array = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    array[:, :] = color
    if add_shape:
        rng = np.random.default_rng(0)
        noise = rng.integers(-25, 25, size=array.shape, dtype=np.int16)
        array = np.clip(array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
        mask = (yy - size[1] / 2) ** 2 + (xx - size[0] / 2) ** 2 < (min(size) / 3) ** 2
        array[mask] = (60, 35, 45)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def synthetic_metadata() -> pd.DataFrame:
    """A small lesion-structured dataset with all seven classes."""

    rows = []
    image_counter = 0
    for class_index, code in enumerate(config.LABEL_ORDER):
        for lesion in range(21):
            for _ in range(2):
                image_counter += 1
                rows.append(
                    {
                        "image_id": f"ISIC_{image_counter:07d}",
                        "lesion_id": f"HAM_{code}_{lesion:03d}",
                        "dx": code.lower(),
                        "dx_type": "histo",
                        "age": 50.0,
                        "sex": "male",
                        "localization": "back",
                        "label": code,
                        "label_index": config.LABEL_INDEX[code],
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_images(tmp_path: Path, synthetic_metadata: pd.DataFrame) -> Path:
    """Write small real image files for the synthetic metadata."""

    directory = tmp_path / "images"
    directory.mkdir()
    for image_id in synthetic_metadata["image_id"]:
        Image.fromarray(
            np.random.default_rng(abs(hash(image_id)) % (2**32)).integers(
                0, 255, size=(96, 96, 3), dtype=np.uint8
            )
        ).save(directory / f"{image_id}.jpg", quality=80)
    return directory

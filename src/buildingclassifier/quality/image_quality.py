"""Image preprocessing and quality scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class QualityFlags:
    """Image quality metadata."""

    load_error: bool
    is_blurry: bool
    blur_score: float
    blur_threshold: float


def _laplacian_variance(image: np.ndarray) -> float:
    """Compute blur score from Laplacian variance."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(variance)


def estimate_quality_score(quality_flags: QualityFlags) -> float:
    """Compute quality score in [0, 1]."""
    if quality_flags.load_error:
        return 0.0

    sharpness_ratio = min(
        1.0, quality_flags.blur_score / max(1.0, quality_flags.blur_threshold * 2.0)
    )
    quality = 0.2 + (0.8 * sharpness_ratio)
    if quality_flags.is_blurry:
        quality *= 0.6
    return float(max(0.0, min(1.0, quality)))


def preprocess_image(
    image_path: str | Path,
    image_size: tuple[int, int],
    blur_threshold: float,
) -> tuple[np.ndarray | None, QualityFlags]:
    """Load and preprocess an image for downstream models.

    Parameters
    ----------
    image_path:
        Path to the source image.
    image_size:
        Target image size as (width, height).
    blur_threshold:
        Laplacian variance threshold for blur detection.

    Returns
    -------
    tuple[np.ndarray | None, QualityFlags]
        Resized BGR image and quality flags.
    """
    path = Path(image_path)
    image = cv2.imread(str(path))

    if image is None:
        return None, QualityFlags(
            load_error=True,
            is_blurry=True,
            blur_score=0.0,
            blur_threshold=float(blur_threshold),
        )

    width, height = image_size
    resized = cv2.resize(image, (int(width), int(height)), interpolation=cv2.INTER_AREA)
    blur_score = _laplacian_variance(resized)
    is_blurry = blur_score < float(blur_threshold)

    return resized, QualityFlags(
        load_error=False,
        is_blurry=is_blurry,
        blur_score=blur_score,
        blur_threshold=float(blur_threshold),
    )

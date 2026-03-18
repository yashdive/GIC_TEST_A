"""Configuration constants and tuning surfaces for the pipeline.

This module centralizes labels, defaults, and weight tables used by scoring
and orchestration so behavior is easy to tune without code edits.
It does not perform model inference or file I/O.
"""

from .labels import (
    CLIP_PRETRAINED,
    CLIP_PROMPT_MODEL,
    DEFAULT_BLUR_THRESHOLD,
    DEFAULT_CURRENT_YEAR,
    DEFAULT_DETECTION_CONFIDENCE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_OCR_LANGUAGES,
    DEFAULT_OCR_MIN_CONFIDENCE,
    DEFAULT_RECENCY_BONUS,
    DEFAULT_RECENCY_WINDOW,
    DEFAULT_TEMPORAL_DECAY,
    TARGET_LABELS,
)
from .weights import WEIGHTS

__all__ = [
    "CLIP_PRETRAINED",
    "CLIP_PROMPT_MODEL",
    "DEFAULT_BLUR_THRESHOLD",
    "DEFAULT_CURRENT_YEAR",
    "DEFAULT_DETECTION_CONFIDENCE",
    "DEFAULT_IMAGE_SIZE",
    "DEFAULT_OCR_LANGUAGES",
    "DEFAULT_OCR_MIN_CONFIDENCE",
    "DEFAULT_RECENCY_BONUS",
    "DEFAULT_RECENCY_WINDOW",
    "DEFAULT_TEMPORAL_DECAY",
    "TARGET_LABELS",
    "WEIGHTS",
]

"""Typed data containers for pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class ImageFeatures:
    """CLIP image embedding."""

    embedding: object | None


@dataclass(frozen=True)
class Detection:
    """Object detection result."""

    label: str
    confidence: float
    bbox: BBox


@dataclass(frozen=True)
class VisualCues:
    """Unified feature vector from all models."""

    door_count: int
    window_count: int
    garage_count: int
    balcony_count: int

    ocr_business_score: float
    phone_found: bool
    keyword_found: bool

    net_signage: float
    professional_signage: float
    residential_context: float

    net_residential: float
    net_commercial: float
    multi_storey: float
    single_storey: float

    scene_single_family: float
    scene_apartment_condo: float
    scene_commercial: float
    scene_mixed_use: float
    scene_empty_land: float


@dataclass(frozen=True)
class ImageInput:
    """Single image metadata."""

    path: str
    year: int | None
    image_id: str


@dataclass(frozen=True)
class LocationInput:
    """Group of images from one location."""

    location_id: str
    images: Sequence[ImageInput]


@dataclass(frozen=True)
class ImageResult:
    """Model outputs for a single image."""

    location_id: str
    image_id: str
    year: int | None
    clip_scene_scores: Mapping[str, float]
    clip_signage: Mapping[str, float]
    clip_structure: Mapping[str, float]
    detected_objects: Sequence[Detection]
    ocr_text: Sequence[str]
    visual_cues: VisualCues
    scores: Mapping[str, float]
    quality_score: float
    prediction: str


@dataclass
class LocationResult:
    """Location-level aggregation output.

    Parameters
    ----------
    location_id:
        Identifier for the location.
    prediction:
        Final predicted label after temporal aggregation.
    aggregated_scores:
        Normalized label distribution after aggregation.
    confidence:
        Confidence bucket based on top-two margin.
    total_weight:
        Sum of per-image temporal-quality weights.
    image_count:
        Number of images considered for the location.
    image_breakdown:
        Per-image debug records used to explain aggregation.
    image_results:
        Optional raw per-image outputs for downstream analysis.
    """

    location_id: str
    prediction: str
    aggregated_scores: dict[str, float]
    confidence: str
    total_weight: float
    image_count: int
    image_breakdown: list[dict[str, float | str | int | None]]
    image_results: list[ImageResult] = field(default_factory=list)

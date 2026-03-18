"""Extract features from detector, OCR, and CLIP outputs."""

from __future__ import annotations

import re
from collections import Counter
from typing import Mapping, Sequence

from buildingclassifier.types import Detection, VisualCues

_PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")
_BUSINESS_KEYWORD_RE = re.compile(
    r"\b(clinic|pharmacy|hospital|dental|medical|restaurant|cafe|salon|barber|"
    r"hotel|motel|office|bank|school|church|insurance|attorney|law\s+office)\b",
    re.IGNORECASE,
)

STRUCTURAL_PRIMITIVES = {"door", "window", "garage", "balcony"}


def extract_cues(
    detected_objects: Sequence[Detection],
    ocr_text: Sequence[str],
    clip_scene_scores: Mapping[str, float],
    clip_signage: Mapping[str, float],
    clip_structure: Mapping[str, float],
) -> VisualCues:
    """Combine detector/OCR/CLIP outputs into a feature vector."""
    counts = Counter(
        detection.label
        for detection in detected_objects
        if detection.label in STRUCTURAL_PRIMITIVES
    )

    joined_text = " ".join(ocr_text)
    phone_found = bool(_PHONE_RE.search(joined_text))
    keyword_found = bool(_BUSINESS_KEYWORD_RE.search(joined_text))

    ocr_business_score = 1.0 if keyword_found else 0.4 if phone_found else 0.0

    net_signage = float(clip_signage.get("net_signage", 0.0))
    professional_signage = float(clip_signage.get("professional_signage", 0.0))
    residential_context = float(clip_signage.get("residential_context", 0.0))

    net_residential = float(clip_structure.get("net_residential", 0.0))
    net_commercial = float(clip_structure.get("net_commercial", 0.0))
    multi_storey = float(clip_structure.get("multi_storey", 0.0))
    single_storey = float(clip_structure.get("single_storey", 0.0))

    return VisualCues(
        door_count=int(counts.get("door", 0)),
        window_count=int(counts.get("window", 0)),
        garage_count=int(counts.get("garage", 0)),
        balcony_count=int(counts.get("balcony", 0)),
        ocr_business_score=ocr_business_score,
        phone_found=phone_found,
        keyword_found=keyword_found,
        net_signage=net_signage,
        professional_signage=professional_signage,
        residential_context=residential_context,
        net_residential=net_residential,
        net_commercial=net_commercial,
        multi_storey=multi_storey,
        single_storey=single_storey,
        scene_single_family=float(clip_scene_scores.get("single_family", 0.0)),
        scene_apartment_condo=float(clip_scene_scores.get("apartment_condo", 0.0)),
        scene_commercial=float(clip_scene_scores.get("commercial", 0.0)),
        scene_mixed_use=float(clip_scene_scores.get("mixed_use", 0.0)),
        scene_empty_land=float(clip_scene_scores.get("empty_land", 0.0)),
    )

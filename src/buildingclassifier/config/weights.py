"""Scoring weights for label-cue contributions.

This table is the primary tuning surface for classification behavior.
Each entry contributes additively as score[label] += weight * cue_value.
The table intentionally contains no procedural scoring logic.
"""

from __future__ import annotations

WEIGHTS: dict[tuple[str, str], float] = {
    # Scene prior anchors because CLIP scene output is the baseline evidence.
    (
        "single_family",
        "scene_single_family",
    ): 4.0,  # Increase to trust CLIP residential scene context more.
    (
        "apartment_condo",
        "scene_apartment_condo",
    ): 4.0,  # Increase to favor apartment priors before structural cues.
    (
        "commercial",
        "scene_commercial",
    ): 4.0,  # Increase to raise default commercial affinity from scene context.
    (
        "mixed_use",
        "scene_mixed_use",
    ): 4.0,  # Increase to let CLIP mixed-use priors influence earlier.
    (
        "empty_land",
        "scene_empty_land",
    ): 4.0,  # Increase to trigger empty-land outcomes from scene evidence faster.
    # Net signage is professional minus residential signage intent.
    ("commercial", "net_signage"): 8.0,  # Increase to push signage-heavy scenes toward commercial.
    ("mixed_use", "net_signage"): 8.0,  # Increase to make signage a stronger mixed-use indicator.
    (
        "single_family",
        "net_signage",
    ): -4.0,  # Decrease (more negative) to penalize signage on single-family more strongly.
    # Structural CLIP cues describe overall residential/commercial character.
    (
        "single_family",
        "net_residential",
    ): 5.0,  # Increase to reinforce residential geometry as single-family.
    (
        "apartment_condo",
        "net_residential",
    ): 2.0,  # Increase to let residential tone support apartments modestly.
    (
        "commercial",
        "net_residential",
    ): -3.0,  # Decrease (more negative) to suppress commercial when residential signal is strong.
    (
        "single_family",
        "net_commercial",
    ): -3.0,  # Decrease (more negative) to suppress single-family under commercial structure cues.
    ("commercial", "net_commercial"): 5.0,  # Increase to reward purpose-built commercial structure.
    (
        "apartment_condo",
        "multi_storey",
    ): 6.0,  # Increase to weight vertical form as apartment evidence.
    (
        "commercial",
        "multi_storey",
    ): 3.0,  # Increase to treat high-rise form as commercial-compatible.
    ("single_family", "single_storey"): 3.0,  # Increase to reward low-rise morphology for homes.
    # OCR business score reflects textual business intent.
    (
        "commercial",
        "ocr_business_score",
    ): 5.0,  # Increase to let explicit text dominate toward commercial.
    (
        "mixed_use",
        "ocr_business_score",
    ): 5.0,  # Increase to elevate mixed-use when business text appears on residential forms.
    (
        "single_family",
        "ocr_business_score",
    ): -2.0,  # Decrease (more negative) to reduce pure residential predictions with business text.
    # Detector-derived primitives are normalized counts.
    (
        "single_family",
        "garage_norm",
    ): 4.0,  # Increase to trust garages as home indicators more strongly.
    (
        "apartment_condo",
        "balcony_norm",
    ): 8.0,  # Increase to make repeated balconies a dominant apartment cue.
}

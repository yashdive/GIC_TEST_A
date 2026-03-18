from buildingclassifier.classification.cue_extractor import extract_cues
from buildingclassifier.types import Detection


def test_cue_extractor_business_keyword_overrides_phone_only() -> None:
    detections = [
        Detection(label="door", confidence=0.9, bbox=(0.0, 0.0, 10.0, 10.0)),
        Detection(label="balcony", confidence=0.7, bbox=(10.0, 10.0, 20.0, 20.0)),
    ]

    cues = extract_cues(
        detected_objects=detections,
        ocr_text=["Main Street Dental Clinic", "Call 704-555-1212"],
        clip_scene_scores={
            "single_family": 0.4,
            "commercial": 0.3,
            "mixed_use": 0.2,
            "apartment_condo": 0.1,
            "empty_land": 0.0,
        },
        clip_signage={"professional_signage": 0.3, "residential_context": 0.1, "net_signage": 0.2},
        clip_structure={
            "multi_storey": 0.2,
            "single_storey": 0.1,
            "net_residential": 0.05,
            "net_commercial": 0.02,
        },
    )

    assert cues.door_count == 1
    assert cues.balcony_count == 1
    assert cues.phone_found is True
    assert cues.keyword_found is True
    assert cues.ocr_business_score == 1.0
    assert cues.net_signage == 0.2


def test_cue_extractor_phone_only_gets_partial_business_score() -> None:
    cues = extract_cues(
        detected_objects=[],
        ocr_text=["Call us at (980) 555-0101"],
        clip_scene_scores={
            "single_family": 0.2,
            "commercial": 0.2,
            "mixed_use": 0.2,
            "apartment_condo": 0.2,
            "empty_land": 0.2,
        },
        clip_signage={"professional_signage": 0.0, "residential_context": 0.0, "net_signage": 0.0},
        clip_structure={
            "multi_storey": 0.0,
            "single_storey": 0.0,
            "net_residential": 0.0,
            "net_commercial": 0.0,
        },
    )

    assert cues.phone_found is True
    assert cues.keyword_found is False
    assert cues.ocr_business_score == 0.4

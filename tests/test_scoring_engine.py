from buildingclassifier.classification.scoring_engine import ScoringEngine
from buildingclassifier.types import VisualCues


def _make_cues(**overrides: float | int | bool) -> VisualCues:
    base = {
        "door_count": 1,
        "window_count": 5,
        "garage_count": 0,
        "balcony_count": 0,
        "ocr_business_score": 0.0,
        "phone_found": False,
        "keyword_found": False,
        "net_signage": 0.0,
        "professional_signage": 0.0,
        "residential_context": 0.0,
        "net_residential": 0.0,
        "net_commercial": 0.0,
        "multi_storey": 0.0,
        "single_storey": 0.0,
        "scene_single_family": 0.0,
        "scene_apartment_condo": 0.0,
        "scene_commercial": 0.0,
        "scene_mixed_use": 0.0,
        "scene_empty_land": 0.0,
    }
    base.update(overrides)
    return VisualCues(**base)


def test_scoring_rules_boost_expected_labels() -> None:
    engine = ScoringEngine(clip_prior_scale=1.0)

    cues = _make_cues(
        scene_single_family=0.35,
        scene_apartment_condo=0.25,
        scene_commercial=0.20,
        scene_mixed_use=0.15,
        scene_empty_land=0.05,
        net_signage=0.18,
        net_residential=0.05,
        net_commercial=0.03,
        multi_storey=0.40,
        single_storey=0.10,
        ocr_business_score=0.4,
        garage_count=0,
        balcony_count=2,
        window_count=5,
        door_count=1,
    )

    scores, prediction = engine.score_and_predict(cues)

    assert scores["single_family"] < 3.0
    assert scores["apartment_condo"] >= 15.0
    assert scores["commercial"] >= 5.0
    assert scores["mixed_use"] >= 3.0
    assert prediction == "apartment_condo"


def test_signage_and_phone_number_boost_commercial() -> None:
    engine = ScoringEngine(clip_prior_scale=1.0)

    cues = _make_cues(
        scene_single_family=0.45,
        scene_apartment_condo=0.10,
        scene_commercial=0.15,
        scene_mixed_use=0.15,
        scene_empty_land=0.15,
        net_signage=0.28,
        net_residential=-0.02,
        net_commercial=0.08,
        multi_storey=0.20,
        single_storey=0.25,
        ocr_business_score=1.0,
        garage_count=0,
        balcony_count=0,
        window_count=1,
        door_count=1,
    )

    scores, prediction = engine.score_and_predict(cues)

    assert scores["commercial"] >= 8.0
    assert scores["mixed_use"] >= 7.0
    assert prediction == "commercial"


def test_no_building_rule_prefers_empty_land() -> None:
    engine = ScoringEngine(clip_prior_scale=1.0)

    cues = _make_cues(
        scene_single_family=0.05,
        scene_apartment_condo=0.05,
        scene_commercial=0.05,
        scene_mixed_use=0.05,
        scene_empty_land=0.80,
        net_signage=0.0,
        net_residential=0.0,
        net_commercial=0.0,
        multi_storey=0.0,
        single_storey=0.0,
        ocr_business_score=0.0,
        garage_count=0,
        balcony_count=0,
        window_count=0,
        door_count=0,
    )

    scores, prediction = engine.score_and_predict(cues)

    assert scores["empty_land"] >= 9.0
    assert prediction == "empty_land"

from buildingclassifier.classification.temporal_aggregator import TemporalAggregator
from buildingclassifier.types import ImageResult, VisualCues


def _empty_cues() -> VisualCues:
    return VisualCues(
        door_count=0,
        window_count=0,
        garage_count=0,
        balcony_count=0,
        ocr_business_score=0.0,
        phone_found=False,
        keyword_found=False,
        net_signage=0.0,
        professional_signage=0.0,
        residential_context=0.0,
        net_residential=0.0,
        net_commercial=0.0,
        multi_storey=0.0,
        single_storey=0.0,
        scene_single_family=0.0,
        scene_apartment_condo=0.0,
        scene_commercial=0.0,
        scene_mixed_use=0.0,
        scene_empty_land=0.0,
    )


def _result(
    image_id: str, year: int, quality: float, scores: dict[str, float], prediction: str
) -> ImageResult:
    return ImageResult(
        location_id="loc_1",
        image_id=image_id,
        year=year,
        clip_scene_scores={},
        clip_signage={},
        clip_structure={},
        detected_objects=[],
        ocr_text=[],
        visual_cues=_empty_cues(),
        scores=scores,
        quality_score=quality,
        prediction=prediction,
    )


def test_temporal_aggregator_normalizes_and_prefers_recent_consensus() -> None:
    aggregator = TemporalAggregator(
        temporal_decay=0.15,
        current_year=2026,
        recency_window=2,
        recency_bonus=1.5,
    )

    image_results = [
        _result(
            "img_old",
            2010,
            1.0,
            {
                "single_family": 20.0,
                "commercial": 1.0,
                "mixed_use": 0.0,
                "apartment_condo": 0.0,
                "empty_land": 0.0,
                "unknown": 0.0,
            },
            "single_family",
        ),
        _result(
            "img_recent_1",
            2025,
            1.0,
            {
                "single_family": 1.0,
                "commercial": 8.0,
                "mixed_use": 0.0,
                "apartment_condo": 0.0,
                "empty_land": 0.0,
                "unknown": 0.0,
            },
            "commercial",
        ),
        _result(
            "img_recent_2",
            2026,
            1.0,
            {
                "single_family": 1.0,
                "commercial": 7.0,
                "mixed_use": 0.0,
                "apartment_condo": 0.0,
                "empty_land": 0.0,
                "unknown": 0.0,
            },
            "commercial",
        ),
    ]

    location = aggregator.aggregate("loc_1", image_results)

    assert location.prediction == "commercial"
    assert abs(sum(location.aggregated_scores.values()) - 1.0) < 1e-6
    assert location.aggregated_scores["commercial"] > location.aggregated_scores["single_family"]


def test_temporal_aggregator_confidence_levels() -> None:
    aggregator = TemporalAggregator(current_year=2026)

    high_margin = aggregator.aggregate(
        "loc_high",
        [
            _result(
                "img1",
                2026,
                1.0,
                {
                    "single_family": 9.0,
                    "commercial": 1.0,
                    "mixed_use": 0.0,
                    "apartment_condo": 0.0,
                    "empty_land": 0.0,
                    "unknown": 0.0,
                },
                "single_family",
            )
        ],
    )
    assert high_margin.confidence == "high"

    medium_margin = aggregator.aggregate(
        "loc_medium",
        [
            _result(
                "img1",
                2026,
                1.0,
                {
                    "single_family": 5.0,
                    "commercial": 3.8,
                    "mixed_use": 0.0,
                    "apartment_condo": 0.0,
                    "empty_land": 0.0,
                    "unknown": 0.0,
                },
                "single_family",
            ),
            _result(
                "img2",
                2026,
                1.0,
                {
                    "single_family": 5.0,
                    "commercial": 3.8,
                    "mixed_use": 0.0,
                    "apartment_condo": 0.0,
                    "empty_land": 0.0,
                    "unknown": 0.0,
                },
                "single_family",
            ),
        ],
    )
    assert medium_margin.confidence in {"medium", "high"}

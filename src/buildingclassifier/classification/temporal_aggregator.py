"""Aggregate image predictions into location labels."""

from __future__ import annotations

import math
from datetime import datetime

from buildingclassifier.config.labels import TARGET_LABELS
from buildingclassifier.types import ImageResult, LocationResult


def _normalise_to_probs(scores: dict[str, float]) -> dict[str, float]:
    """Normalize non-negative scores into a probability distribution."""
    total = sum(max(value, 0.0) for value in scores.values())
    if total <= 0.0:
        uniform = 1.0 / max(1, len(scores))
        return {key: uniform for key in scores}
    return {key: max(value, 0.0) / total for key, value in scores.items()}


class TemporalAggregator:
    """Combines image predictions with time/quality weighting."""

    def __init__(
        self,
        labels: list[str] | None = None,
        temporal_decay: float = 0.15,
        current_year: int | None = None,
        recency_window: int = 3,
        recency_bonus: float = 1.5,
    ) -> None:
        self.labels = list(labels or TARGET_LABELS)
        self.temporal_decay = float(temporal_decay)
        self.current_year = int(current_year) if current_year is not None else datetime.now().year
        self.recency_window = int(recency_window)
        self.recency_bonus = float(recency_bonus)

    def temporal_weight(self, image_year: int | None) -> float:
        """Compute age decay weight for an image."""
        if image_year is None:
            return 0.2
        age = max(0, self.current_year - int(image_year))
        return math.exp(-self.temporal_decay * age)

    def aggregate(self, location_id: str, image_results: list[ImageResult]) -> LocationResult:
        """Combine image results into a final location prediction."""
        if not image_results:
            return LocationResult(
                location_id=location_id,
                prediction="unknown",
                aggregated_scores={label: 0.0 for label in self.labels},
                confidence="low",
                total_weight=0.0,
                image_count=0,
                image_breakdown=[],
                image_results=[],
            )

        totals: dict[str, float] = {label: 0.0 for label in self.labels}
        total_weight = 0.0
        breakdown: list[dict[str, float | str | int | None]] = []

        for result in image_results:
            quality = max(0.0, min(1.0, float(result.quality_score)))
            temporal = self.temporal_weight(result.year)
            combined_weight = temporal * quality
            if combined_weight <= 0.0:
                continue

            probs = _normalise_to_probs(dict(result.scores))
            image_prediction = max(probs, key=lambda label: probs[label])

            for label in self.labels:
                totals[label] += float(probs.get(label, 0.0)) * combined_weight

            total_weight += combined_weight
            breakdown.append(
                {
                    "image_id": result.image_id,
                    "year": result.year,
                    "temporal_weight": round(temporal, 4),
                    "quality_score": round(quality, 4),
                    "combined_weight": round(combined_weight, 4),
                    "prediction": image_prediction,
                    "top_prob": round(float(probs.get(image_prediction, 0.0)), 4),
                }
            )

        if total_weight <= 0.0:
            return LocationResult(
                location_id=location_id,
                prediction="unknown",
                aggregated_scores={label: 0.0 for label in self.labels},
                confidence="low",
                total_weight=0.0,
                image_count=len(image_results),
                image_breakdown=breakdown,
                image_results=image_results,
            )

        avg_probs = {label: round(totals[label] / total_weight, 6) for label in self.labels}
        prediction = max(avg_probs, key=lambda label: avg_probs[label])

        recent = sorted(breakdown, key=lambda item: (item.get("year") or 0), reverse=True)[
            : self.recency_window
        ]
        recent_predictions = [str(item["prediction"]) for item in recent if "prediction" in item]

        if self.recency_bonus > 1.0 and len(recent) >= 2 and len(set(recent_predictions)) == 1:
            consensus_label = recent_predictions[0]
            avg_probs[consensus_label] = round(avg_probs[consensus_label] * self.recency_bonus, 6)
            total = sum(avg_probs.values())
            avg_probs = {key: round(value / total, 6) for key, value in avg_probs.items()}
            prediction = max(avg_probs, key=lambda label: avg_probs[label])

        sorted_probs = sorted(avg_probs.values(), reverse=True)
        margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) >= 2 else 1.0
        if margin >= 0.20:
            confidence = "high"
        elif margin >= 0.08:
            confidence = "medium"
        else:
            confidence = "low"

        return LocationResult(
            location_id=location_id,
            prediction=prediction,
            aggregated_scores=avg_probs,
            confidence=confidence,
            total_weight=round(total_weight, 6),
            image_count=len(image_results),
            image_breakdown=breakdown,
            image_results=image_results,
        )

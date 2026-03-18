"""Score images into building type labels."""

from __future__ import annotations

from dataclasses import asdict

from buildingclassifier.config.labels import TARGET_LABELS
from buildingclassifier.config.weights import WEIGHTS
from buildingclassifier.types import VisualCues


def _interactions(cues: dict[str, float]) -> list[tuple[str, float]]:
    """Compute cross-cue interaction bonuses."""
    bonuses: list[tuple[str, float]] = []

    net_signage = float(cues.get("net_signage", 0.0))
    net_residential = float(cues.get("net_residential", 0.0))
    ocr = float(cues.get("ocr_business_score", 0.0))
    scene_empty_land = float(cues.get("scene_empty_land", 0.0))
    multi_storey = float(cues.get("multi_storey", 0.0))
    single_storey = float(cues.get("single_storey", 0.0))
    garage_count = int(cues.get("garage_count", 0.0))
    balcony_count = int(cues.get("balcony_count", 0.0))

    if net_residential > 0 and net_signage > 0:
        bonuses.append(("mixed_use", net_residential * net_signage * 30.0))

    if net_residential > 0 and ocr > 0:
        bonuses.append(("mixed_use", net_residential * ocr * 20.0))

    if net_residential > 0.02 and net_signage < 0:
        bonuses.append(("single_family", net_residential * abs(net_signage) * 20.0))

    if garage_count > 0 and net_residential > 0 and ocr == 0.0 and net_signage <= 0:
        bonuses.append(("single_family", garage_count * 3.0))

    door_count = int(cues.get("door_count", 0.0))
    if door_count >= 2:
        bonuses.append(("apartment_condo", (door_count - 1) * 3.0))

    if balcony_count > 0 and multi_storey > single_storey:
        bonuses.append(("apartment_condo", balcony_count * 4.0))

    if scene_empty_land > 0.25 and int(cues.get("door_count", 0.0)) == 0:
        bonuses.append(("empty_land", scene_empty_land * 8.0))

    return bonuses


class ScoringEngine:
    """Maps cues to per-label scores."""

    def __init__(
        self,
        weights: dict[tuple[str, str], float] | None = None,
        clip_prior_scale: float = 1.0,
    ) -> None:
        self.weights = weights if weights is not None else WEIGHTS
        self.clip_prior_scale = float(clip_prior_scale)

    def score(self, cues: VisualCues) -> dict[str, float]:
        """Compute per-label scores from features."""
        scores: dict[str, float] = {label: 0.0 for label in TARGET_LABELS}
        normalised_cues = {
            key: float(value)
            for key, value in asdict(cues).items()
            if isinstance(value, (int, float, bool))
        }

        normalised_cues["garage_norm"] = min(1.0, float(cues.garage_count) / 1.0)
        normalised_cues["balcony_norm"] = min(1.0, float(cues.balcony_count) / 3.0)

        for key in (
            "scene_single_family",
            "scene_apartment_condo",
            "scene_commercial",
            "scene_mixed_use",
            "scene_empty_land",
        ):
            normalised_cues[key] = float(normalised_cues.get(key, 0.0)) * self.clip_prior_scale

        for (label, cue_key), weight in self.weights.items():
            if label not in scores:
                continue
            scores[label] += float(weight) * float(normalised_cues.get(cue_key, 0.0))

        for label, bonus in _interactions(normalised_cues):
            if label in scores:
                scores[label] += bonus

        scores = {key: max(0.0, value) for key, value in scores.items()}
        if max(scores.values()) == 0.0:
            scores["unknown"] = 1.0

        return {key: round(value, 6) for key, value in scores.items()}

    def predict(self, scores: dict[str, float]) -> str:
        """Get the top-scoring label."""
        if not scores:
            return "unknown"
        return max(scores, key=lambda label: scores[label])

    def score_and_predict(self, cues: VisualCues) -> tuple[dict[str, float], str]:
        """Score features and return best label."""

        scores = self.score(cues)
        return scores, self.predict(scores)

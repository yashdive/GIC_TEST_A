"""Classification-stage modules for cue fusion and score aggregation.

This package transforms model outputs into cues, scores labels, and aggregates
results over time at the location level.
It does not manage CLI argument parsing or model instantiation.
"""

from .cue_extractor import extract_cues
from .scoring_engine import ScoringEngine
from .temporal_aggregator import TemporalAggregator

__all__ = ["ScoringEngine", "TemporalAggregator", "extract_cues"]

"""Public package surface for the building classifier pipeline.

This package exposes the orchestrator and strongly-typed result objects.
It is the production entry point for batch and location-level inference.
It does not contain notebook-only experimentation utilities.
"""

from .pipeline import Pipeline
from .types import (
    BBox,
    Detection,
    ImageFeatures,
    ImageInput,
    ImageResult,
    LocationInput,
    LocationResult,
    VisualCues,
)

__all__ = [
    "BBox",
    "Detection",
    "ImageFeatures",
    "ImageInput",
    "ImageResult",
    "LocationInput",
    "LocationResult",
    "Pipeline",
    "VisualCues",
]

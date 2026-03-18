"""Model wrappers used by the pipeline orchestrator.

These wrappers isolate third-party model loading and inference behavior from
scoring and aggregation logic.
They do not implement cue fusion or label decision policies.
"""

from .clip_model import CLIPModel
from .detector import GroundingDINODetector
from .ocr import OCREngine

__all__ = ["CLIPModel", "GroundingDINODetector", "OCREngine"]

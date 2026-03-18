"""Global labels and default constants for pipeline behavior.

Each constant documents the control surface exposed via YAML configuration.
Higher or lower values change model sensitivity and aggregation behavior.
This module is constants-only and contains no runtime business logic.
"""

from __future__ import annotations

from datetime import datetime

# Target class order used across scoring, aggregation, and output serialization.
# Reordering changes score column ordering and may affect downstream consumers.
TARGET_LABELS: list[str] = [
    "single_family",
    "apartment_condo",
    "commercial",
    "mixed_use",
    "empty_land",
    "unknown",
]

# CLIP backbone identifier. Larger models may improve semantic quality but
# increase inference latency and memory footprint.
CLIP_PROMPT_MODEL = "ViT-B-32"

# CLIP pretraining weights. Changing this can alter embedding behavior and
# shift calibration of all scene/signage/structure scores.
CLIP_PRETRAINED = "laion2b_s34b_b79k"

# Preprocessing target image size (width, height). Increasing this can improve
# small-detail visibility but raises compute and memory per image.
DEFAULT_IMAGE_SIZE: tuple[int, int] = (224, 224)

# Blur threshold based on Laplacian variance. Increasing it marks more images
# as blurry (lower quality weight); decreasing it is more permissive.
DEFAULT_BLUR_THRESHOLD = 100.0

# Detector confidence floor. Increasing reduces false positives but can miss
# weak true detections; decreasing raises recall with more noise.
DEFAULT_DETECTION_CONFIDENCE = 0.3

# OCR language pack list. Adding languages broadens text coverage but increases
# OCR initialization and inference cost.
DEFAULT_OCR_LANGUAGES: list[str] = ["en"]

# OCR confidence floor. Increasing removes noisy text but can drop faint text;
# decreasing keeps more uncertain OCR results.
DEFAULT_OCR_MIN_CONFIDENCE = 0.2

# Temporal decay factor for image age weighting. Increasing amplifies recency;
# decreasing keeps older imagery influential for longer.
DEFAULT_TEMPORAL_DECAY = 0.15

# Number of recent images used for consensus bonus. Increasing requires broader
# recency agreement; decreasing makes consensus easier to trigger.
DEFAULT_RECENCY_WINDOW = 3

# Multiplier applied when recent predictions agree. Increasing gives stronger
# preference to recent consensus; setting to 1.0 disables the effect.
DEFAULT_RECENCY_BONUS = 1.5

# Default reference year for temporal age calculations. Increasing makes all
# historical images older and therefore less influential.
DEFAULT_CURRENT_YEAR = datetime.now().year

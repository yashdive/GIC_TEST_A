"""Main pipeline orchestrator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml
from tqdm import tqdm

from buildingclassifier.classification.cue_extractor import extract_cues
from buildingclassifier.classification.scoring_engine import ScoringEngine
from buildingclassifier.classification.temporal_aggregator import TemporalAggregator
from buildingclassifier.config.labels import (
    CLIP_PRETRAINED,
    CLIP_PROMPT_MODEL,
    DEFAULT_BLUR_THRESHOLD,
    DEFAULT_CURRENT_YEAR,
    DEFAULT_DETECTION_CONFIDENCE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_OCR_LANGUAGES,
    DEFAULT_OCR_MIN_CONFIDENCE,
    DEFAULT_RECENCY_BONUS,
    DEFAULT_RECENCY_WINDOW,
    DEFAULT_TEMPORAL_DECAY,
    TARGET_LABELS,
)
from buildingclassifier.models.clip_model import CLIPModel
from buildingclassifier.models.detector import GroundingDINODetector
from buildingclassifier.models.ocr import OCREngine
from buildingclassifier.quality.image_quality import estimate_quality_score, preprocess_image
from buildingclassifier.types import (
    Detection,
    ImageFeatures,
    ImageInput,
    ImageResult,
    LocationInput,
    LocationResult,
)
from buildingclassifier.utils.image_utils import load_locations_from_data_dir, parse_year_from_name
from buildingclassifier.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class PipelineConfig:
    """Pipeline configuration container."""

    labels: list[str]
    image_size: tuple[int, int]
    blur_threshold: float

    clip_model_name: str
    clip_pretrained: str

    detector_model_config: str
    detector_weights_url: str
    detector_confidence_threshold: float

    ocr_languages: list[str]
    ocr_min_confidence: float

    clip_prior_scale: float

    temporal_decay: float
    current_year: int
    recency_window: int
    recency_bonus: float


class Pipeline:
    """End-to-end building classification pipeline.

    Parameters
    ----------
    config:
        Fully resolved pipeline configuration.
    clip_model:
        Optional pre-initialized CLIP model wrapper.
    detector:
        Optional pre-initialized GroundingDINO detector wrapper.
    ocr_engine:
        Optional pre-initialized OCR wrapper.
    scoring_engine:
        Optional pre-initialized scoring engine.
    temporal_aggregator:
        Optional pre-initialized temporal aggregator.
    """

    def __init__(
        self,
        config: PipelineConfig,
        clip_model: CLIPModel | None = None,
        detector: GroundingDINODetector | None = None,
        ocr_engine: OCREngine | None = None,
        scoring_engine: ScoringEngine | None = None,
        temporal_aggregator: TemporalAggregator | None = None,
    ) -> None:
        self.config = config
        self.clip_model = clip_model or CLIPModel(
            labels=self.config.labels,
            model_name=self.config.clip_model_name,
            pretrained=self.config.clip_pretrained,
        )
        self.detector = detector or GroundingDINODetector(
            model_config=self.config.detector_model_config,
            weights_url=self.config.detector_weights_url,
            confidence_threshold=self.config.detector_confidence_threshold,
        )
        self.ocr_engine = ocr_engine or OCREngine(
            languages=self.config.ocr_languages,
            min_confidence=self.config.ocr_min_confidence,
        )
        self.scoring_engine = scoring_engine or ScoringEngine(
            clip_prior_scale=self.config.clip_prior_scale,
        )
        self.temporal_aggregator = temporal_aggregator or TemporalAggregator(
            labels=self.config.labels,
            temporal_decay=self.config.temporal_decay,
            current_year=self.config.current_year,
            recency_window=self.config.recency_window,
            recency_bonus=self.config.recency_bonus,
        )

    @classmethod
    def from_config(cls, config_path: str | Path) -> Pipeline:
        """Create a pipeline instance from YAML configuration.

        Parameters
        ----------
        config_path:
            Path to a YAML configuration file.

        Returns
        -------
        Pipeline
            Ready-to-run pipeline with initialized components.
        """
        config = cls._load_pipeline_config(config_path)
        return cls(config=config)

    @staticmethod
    def _load_pipeline_config(config_path: str | Path) -> PipelineConfig:
        """Load and resolve YAML config into a typed pipeline config."""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}

        if not isinstance(raw, dict):
            raise ValueError("Config root must be a mapping")

        def _as_dict(value: object) -> dict[str, object]:
            if isinstance(value, dict):
                return {str(key): inner for key, inner in value.items()}
            return {}

        def _as_float(value: object, default: float) -> float:
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                try:
                    return float(value)
                except ValueError:
                    return default
            return default

        def _as_int(value: object, default: int) -> int:
            if isinstance(value, int):
                return value
            if isinstance(value, float):
                return int(value)
            if isinstance(value, str):
                try:
                    return int(value)
                except ValueError:
                    return default
            return default

        def _as_str_list(value: object, default: list[str]) -> list[str]:
            if isinstance(value, list):
                return [str(item) for item in value]
            return list(default)

        project = _as_dict(raw.get("project"))
        models = _as_dict(raw.get("models"))
        clip = _as_dict(models.get("clip"))
        detector = _as_dict(models.get("detector", models.get("yolo")))
        ocr = _as_dict(models.get("ocr"))
        quality = _as_dict(raw.get("quality", raw.get("preprocessing")))
        reasoning = _as_dict(raw.get("reasoning"))
        aggregation = _as_dict(raw.get("aggregation"))

        labels_obj = raw.get("labels")
        labels = (
            [str(item) for item in labels_obj]
            if isinstance(labels_obj, list)
            else list(TARGET_LABELS)
        )

        image_size_obj = quality.get("image_size", list(DEFAULT_IMAGE_SIZE))
        if isinstance(image_size_obj, list) and len(image_size_obj) == 2:
            image_size = (int(image_size_obj[0]), int(image_size_obj[1]))
        else:
            image_size = DEFAULT_IMAGE_SIZE

        return PipelineConfig(
            labels=labels,
            image_size=image_size,
            blur_threshold=_as_float(quality.get("blur_threshold"), DEFAULT_BLUR_THRESHOLD),
            clip_model_name=str(clip.get("model_name", CLIP_PROMPT_MODEL)),
            clip_pretrained=str(clip.get("pretrained", CLIP_PRETRAINED)),
            detector_model_config=str(detector.get("model_config", "GroundingDINO_SwinT_OGC.py")),
            detector_weights_url=str(
                detector.get(
                    "weights_url",
                    "https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth",
                )
            ),
            detector_confidence_threshold=_as_float(
                detector.get("confidence_threshold"),
                DEFAULT_DETECTION_CONFIDENCE,
            ),
            ocr_languages=_as_str_list(ocr.get("languages"), DEFAULT_OCR_LANGUAGES),
            ocr_min_confidence=_as_float(ocr.get("min_confidence"), DEFAULT_OCR_MIN_CONFIDENCE),
            clip_prior_scale=_as_float(
                reasoning.get("clip_prior_scale", reasoning.get("clip_prior_weight")),
                1.0,
            ),
            temporal_decay=_as_float(aggregation.get("temporal_decay"), DEFAULT_TEMPORAL_DECAY),
            current_year=_as_int(project.get("current_year"), DEFAULT_CURRENT_YEAR),
            recency_window=_as_int(aggregation.get("recency_window"), DEFAULT_RECENCY_WINDOW),
            recency_bonus=_as_float(aggregation.get("recency_bonus"), DEFAULT_RECENCY_BONUS),
        )

    def run_location(self, image_paths: Sequence[str | Path], location_id: str) -> LocationResult:
        """Process one location with image-level and temporal inference."""
        images: list[ImageInput] = []
        for path in image_paths:
            image_path = Path(path)
            year = parse_year_from_name(image_path.stem) or parse_year_from_name(image_path.name)
            images.append(
                ImageInput(
                    path=str(image_path),
                    year=year,
                    image_id=image_path.stem,
                )
            )

        location_input = LocationInput(location_id=location_id, images=images)
        return self._run_location_input(location_input)

    def run_batch(
        self,
        locations: Sequence[LocationInput],
        show_image_progress: bool = False,
    ) -> list[LocationResult]:
        """Run pipeline across multiple locations."""
        results: list[LocationResult] = []
        for location in locations:
            result = self._run_location_input(location, show_image_progress=show_image_progress)
            logger.info(
                "location_id=%s prediction=%s confidence=%s image_count=%s",
                result.location_id,
                result.prediction,
                result.confidence,
                result.image_count,
            )
            results.append(result)
        return results

    def run_data_dir(
        self,
        data_dir: str | Path,
        show_image_progress: bool = False,
    ) -> list[LocationResult]:
        """Load locations from directory and run batch inference."""
        locations = load_locations_from_data_dir(data_dir)
        logger.info("Loaded %s locations from %s", len(locations), data_dir)
        return self.run_batch(locations, show_image_progress=show_image_progress)

    def _run_location_input(
        self,
        location: LocationInput,
        show_image_progress: bool = False,
    ) -> LocationResult:
        """Run full image pipeline for one typed location input."""
        image_results: list[ImageResult] = []
        total_images = len(location.images)
        logger.info(
            "location_id=%s started image_count=%s",
            location.location_id,
            total_images,
        )

        image_iterable: Sequence[ImageInput] | tqdm[ImageInput]
        image_iterable = location.images
        progress_bar: tqdm[ImageInput] | None = None
        if show_image_progress:
            progress_bar = tqdm(
                location.images,
                desc=f"Images [{location.location_id}]",
                unit="img",
                leave=False,
                position=1,
            )
            image_iterable = progress_bar

        for image_index, image in enumerate(image_iterable, start=1):
            try:
                image_result = self._run_single_image(location.location_id, image)
                image_results.append(image_result)
                if progress_bar is not None:
                    progress_bar.set_postfix_str(f"{image.image_id} -> {image_result.prediction}")
                    tqdm.write(
                        f"  ✓ image {image_index}/{total_images} | {image.image_id} "
                        f"-> {image_result.prediction} | quality={image_result.quality_score:.3f}"
                    )
                else:
                    logger.info(
                        "location_id=%s image_progress=%s/%s image_id=%s prediction=%s quality=%.4f",
                        location.location_id,
                        image_index,
                        total_images,
                        image.image_id,
                        image_result.prediction,
                        image_result.quality_score,
                    )
            except Exception as exc:
                if progress_bar is not None:
                    tqdm.write(f"  ✗ image {image_index}/{total_images} | {image.image_id} failed")
                logger.warning(
                    "location_id=%s image_progress=%s/%s image_id=%s processing_failed=%s",
                    location.location_id,
                    image_index,
                    total_images,
                    image.image_id,
                    exc,
                )

        if progress_bar is not None:
            progress_bar.close()

        return self.temporal_aggregator.aggregate(location.location_id, image_results)

    def _run_single_image(self, location_id: str, image: ImageInput) -> ImageResult:
        """Process one image through preprocessing, models, and scoring."""
        processed_image, quality_flags = preprocess_image(
            image_path=image.path,
            image_size=self.config.image_size,
            blur_threshold=self.config.blur_threshold,
        )
        quality_score = estimate_quality_score(quality_flags)

        image_features = self._safe_image_features(processed_image)
        clip_scene_scores = self._safe_scene_scores(processed_image, image_features)
        clip_signage = self._safe_signage_scores(processed_image, image_features)
        clip_structure = self._safe_structure_scores(processed_image, image_features)
        detections = self._safe_detect(image.path)
        ocr_text = self._safe_ocr(image.path)

        visual_cues = extract_cues(
            detected_objects=detections,
            ocr_text=ocr_text,
            clip_scene_scores=clip_scene_scores,
            clip_signage=clip_signage,
            clip_structure=clip_structure,
        )
        scores, prediction = self.scoring_engine.score_and_predict(visual_cues)

        return ImageResult(
            location_id=location_id,
            image_id=image.image_id,
            year=image.year,
            clip_scene_scores=clip_scene_scores,
            clip_signage=clip_signage,
            clip_structure=clip_structure,
            detected_objects=detections,
            ocr_text=ocr_text,
            visual_cues=visual_cues,
            scores=scores,
            quality_score=quality_score,
            prediction=prediction,
        )

    def _safe_image_features(self, image: np.ndarray | None) -> ImageFeatures:
        """Extract CLIP image features (reused across heads)."""
        try:
            if image is None:
                return ImageFeatures(embedding=None)
            return self.clip_model.image_features(image)
        except Exception as exc:
            logger.warning("CLIP feature encoding failed; using empty features: %s", exc)
            return ImageFeatures(embedding=None)

    def _safe_scene_scores(
        self,
        image: np.ndarray | None,
        image_features: ImageFeatures | None,
    ) -> dict[str, float]:
        """Get scene scores with fallback on failure."""
        try:
            if image is None:
                return self.clip_model.predict_scene(None)
            return self.clip_model.predict_scene(image, image_features=image_features)
        except Exception as exc:
            logger.warning("CLIP scene scoring failed; using uniform priors: %s", exc)
            value = 1.0 / float(len(self.config.labels))
            return {label: value for label in self.config.labels}

    def _safe_signage_scores(
        self,
        image: np.ndarray | None,
        image_features: ImageFeatures | None,
    ) -> dict[str, float]:
        """Get signage scores with fallback on failure."""
        default = {
            "professional_signage": 0.0,
            "residential_context": 0.0,
            "net_signage": 0.0,
        }
        try:
            if image is None:
                return default
            return self.clip_model.score_signage(image, image_features=image_features)
        except Exception as exc:
            logger.warning("CLIP signage scoring failed; using defaults: %s", exc)
            return default

    def _safe_structure_scores(
        self,
        image: np.ndarray | None,
        image_features: ImageFeatures | None,
    ) -> dict[str, float]:
        """Get structure scores with fallback on failure."""
        default = {
            "multi_storey": 0.0,
            "single_storey": 0.0,
            "residential_character": 0.0,
            "commercial_character": 0.0,
            "net_residential": 0.0,
            "net_commercial": 0.0,
        }
        try:
            if image is None:
                return default
            return self.clip_model.score_structure(image, image_features=image_features)
        except Exception as exc:
            logger.warning("CLIP structure scoring failed; using defaults: %s", exc)
            return default

    def _safe_detect(self, image_path: str) -> list[Detection]:
        """Detect objects with fallback on failure."""
        try:
            return self.detector.detect(image_path)
        except Exception as exc:
            logger.warning(
                "Detector failed for %s; returning empty detections: %s", image_path, exc
            )
            return []

    def _safe_ocr(self, image_path: str) -> list[str]:
        """Extract text with fallback on failure."""
        try:
            return self.ocr_engine.extract_text(image_path)
        except Exception as exc:
            logger.warning("OCR failed for %s; returning empty text: %s", image_path, exc)
            return []

    @staticmethod
    def image_result_to_record(result: ImageResult) -> dict[str, object]:
        """Serialize ImageResult to JSON-compatible dict."""
        return {
            "location_id": result.location_id,
            "image_id": result.image_id,
            "year": result.year,
            "clip_scene_scores": dict(result.clip_scene_scores),
            "clip_signage": dict(result.clip_signage),
            "clip_structure": dict(result.clip_structure),
            "detected_objects": [
                {
                    "label": detection.label,
                    "confidence": float(detection.confidence),
                    "bbox": [float(value) for value in detection.bbox],
                }
                for detection in result.detected_objects
            ],
            "ocr_text": list(result.ocr_text),
            "visual_cues": asdict(result.visual_cues),
            "scores": dict(result.scores),
            "quality_score": float(result.quality_score),
            "prediction": result.prediction,
        }

    @staticmethod
    def location_result_to_row(result: LocationResult) -> dict[str, object]:
        """Convert LocationResult into a flat CSV row.

        Parameters
        ----------
        result:
            Location-level aggregated result.

        Returns
        -------
        dict[str, object]
            Flat output row suitable for CSV export.
        """
        row: dict[str, object] = {
            "location_id": result.location_id,
            "prediction": result.prediction,
            "image_count": result.image_count,
            "total_weight": result.total_weight,
            "confidence": result.confidence,
        }
        for label, score in result.aggregated_scores.items():
            row[f"score_{label}"] = score
        return row

    @staticmethod
    def collect_intermediate_records(results: Sequence[LocationResult]) -> list[dict[str, object]]:
        """Flatten location results to image-level records for JSONL output.

        Parameters
        ----------
        results:
            Sequence of location-level results containing image outputs.

        Returns
        -------
        list[dict[str, object]]
            Serialized image-level records.
        """
        records: list[dict[str, object]] = []
        for location in results:
            for image_result in location.image_results:
                records.append(Pipeline.image_result_to_record(image_result))
        return records

    @staticmethod
    def collect_prediction_rows(results: Sequence[LocationResult]) -> list[dict[str, object]]:
        """Flatten location results to CSV-ready row dictionaries.

        Parameters
        ----------
        results:
            Sequence of location-level results.

        Returns
        -------
        list[dict[str, object]]
            Flat output rows.
        """
        return [Pipeline.location_result_to_row(result) for result in results]

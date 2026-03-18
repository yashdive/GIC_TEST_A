"""GroundingDINO detector for structural primitives."""

from __future__ import annotations

import warnings
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np
from PIL import Image

from buildingclassifier.types import Detection
from buildingclassifier.utils.logger import get_logger

logger = get_logger(__name__)

try:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Importing from timm\.models\.layers is deprecated.*",
            category=FutureWarning,
        )
        import groundingdino
        from groundingdino.util.inference import Model

    GROUNDINGDINO_AVAILABLE = True
except Exception:
    groundingdino = None
    Model = None
    GROUNDINGDINO_AVAILABLE = False

try:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    TRANSFORMERS_GDINO_AVAILABLE = True
except Exception:
    torch = None
    AutoModelForZeroShotObjectDetection = None
    AutoProcessor = None
    TRANSFORMERS_GDINO_AVAILABLE = False


class GroundingDINODetector:
    """Detects doors, windows, garages, and balconies."""

    DEFAULT_PROMPTS = ["door", "window", "garage", "balcony"]

    _LABEL_MIN_CONFIDENCE: dict[str, float] = {
        "garage": 0.75,
        "balcony": 0.55,
        "door": 0.45,
        "window": 0.35,
    }

    def __init__(
        self,
        model_config: str,
        weights_url: str,
        confidence_threshold: float,
        text_threshold: float = 0.25,
        text_prompts: list[str] | None = None,
        hf_model_id: str = "IDEA-Research/grounding-dino-base",
    ) -> None:
        self.model = None
        self.hf_model = None
        self.hf_processor = None
        self.backend = "none"
        self.confidence_threshold = float(confidence_threshold)
        self.text_threshold = float(text_threshold)
        self.text_prompts = list(text_prompts or self.DEFAULT_PROMPTS)
        self.device = "cpu"

        if GROUNDINGDINO_AVAILABLE:
            try:
                if Model is None:
                    raise RuntimeError("GroundingDINO Model class unavailable")
                config_path = self._resolve_model_config_path(model_config)
                checkpoint_path = self._resolve_checkpoint_path(weights_url)
                self.model = Model(
                    model_config_path=str(config_path),
                    model_checkpoint_path=str(checkpoint_path),
                    device=self.device,
                )
                self.backend = "groundingdino-py"
                logger.info("GroundingDINO backend initialized with config=%s", config_path.name)
            except Exception as exc:
                logger.warning("GroundingDINO native backend failed: %s", exc)
                self.model = None

        if self.model is None:
            self._init_transformers_fallback(hf_model_id=hf_model_id)

    def _init_transformers_fallback(self, hf_model_id: str) -> None:
        """Setup HF fallback detector backend."""
        if (
            not TRANSFORMERS_GDINO_AVAILABLE
            or AutoProcessor is None
            or AutoModelForZeroShotObjectDetection is None
            or torch is None
        ):
            logger.warning("Transformers GroundingDINO fallback unavailable.")
            return

        try:
            self.hf_processor = AutoProcessor.from_pretrained(hf_model_id)
            self.hf_model = AutoModelForZeroShotObjectDetection.from_pretrained(hf_model_id)
            self.hf_model = self.hf_model.to(self.device)
            self.hf_model.eval()
            self.backend = "transformers"
            logger.info("Transformers GroundingDINO fallback initialized model=%s", hf_model_id)
        except Exception as exc:
            logger.warning("Transformers GroundingDINO fallback failed: %s", exc)
            self.hf_model = None
            self.hf_processor = None

    def _resolve_model_config_path(self, model_config: str) -> Path:
        """Find config file (local or in package)."""
        config_path = Path(model_config)
        if config_path.exists():
            return config_path

        if groundingdino is None:
            raise RuntimeError("GroundingDINO package unavailable")

        package_config_path = (
            Path(groundingdino.__file__).resolve().parent / "config" / model_config
        )
        if package_config_path.exists():
            return package_config_path

        raise FileNotFoundError(
            f"GroundingDINO config not found: {model_config}. Provide a valid file path or package config name."
        )

    def _resolve_checkpoint_path(self, weights_url: str) -> Path:
        """Find/download checkpoint from URL or local path."""
        checkpoint_path = Path(weights_url)
        if checkpoint_path.exists():
            return checkpoint_path

        if weights_url.startswith("http://") or weights_url.startswith("https://"):
            cache_dir = Path.home() / ".cache" / "groundingdino"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached_file = cache_dir / Path(weights_url).name
            if not cached_file.exists():
                logger.info("Downloading GroundingDINO checkpoint to %s", cached_file)
                urlretrieve(weights_url, cached_file)
            return cached_file

        raise FileNotFoundError(
            f"GroundingDINO checkpoint not found: {weights_url}. Provide local path or valid HTTP(S) URL."
        )

    @staticmethod
    def _to_bgr_image(image: str | Path | np.ndarray | Image.Image) -> np.ndarray | None:
        """Convert image input to BGR ndarray."""
        if isinstance(image, (str, Path)):
            loaded = cv2.imread(str(image))
            return loaded

        if isinstance(image, Image.Image):
            rgb = np.array(image.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            return image

        return None

    def _map_detected_label(self, label: str) -> str:
        """Normalize detected label to configured prompts."""
        label_key = label.lower().strip()
        for prompt in self.text_prompts:
            prompt_key = prompt.lower().strip()
            if prompt_key in label_key or label_key in prompt_key:
                return prompt
        return label_key

    def _filter_detections(self, detections: list[Detection]) -> list[Detection]:
        """Filter detections by label-specific confidence thresholds."""
        filtered: list[Detection] = []
        for detection in detections:
            min_conf = self._LABEL_MIN_CONFIDENCE.get(detection.label, 0.0)
            if detection.confidence >= min_conf:
                filtered.append(detection)
        return filtered

    def detect(self, image: str | Path | np.ndarray | Image.Image) -> list[Detection]:
        """Detect structural primitives in an image.

        Parameters
        ----------
        image:
            Image path, ndarray, or PIL image.

        Returns
        -------
        list[Detection]
            Filtered detections with label, confidence, and bbox.
        """
        if self.model is None and self.hf_model is None:
            logger.warning("Detector backend unavailable; returning empty detections.")
            return []

        image_array = self._to_bgr_image(image)
        if image_array is None:
            logger.warning("Detector failed to read image input: %s", image)
            return []

        try:
            if self.backend == "groundingdino-py" and self.model is not None:
                detections = self.model.predict_with_classes(
                    image=image_array,
                    classes=self.text_prompts,
                    box_threshold=self.confidence_threshold,
                    text_threshold=self.text_threshold,
                )

                results: list[Detection] = []
                boxes = getattr(detections, "xyxy", None)
                confidences = getattr(detections, "confidence", None)
                class_ids = getattr(detections, "class_id", None)
                if boxes is None or len(boxes) == 0:
                    return []

                for index, box in enumerate(boxes):
                    confidence = float(confidences[index]) if confidences is not None else 0.0
                    if confidence < self.confidence_threshold:
                        continue

                    class_index = -1
                    if class_ids is not None:
                        raw_class_id = class_ids[index]
                        if raw_class_id is not None:
                            try:
                                class_index = int(raw_class_id)
                            except (TypeError, ValueError):
                                class_index = -1

                    if 0 <= class_index < len(self.text_prompts):
                        label = self.text_prompts[class_index]
                    else:
                        label = "unknown"

                    raw_bbox = box.tolist()
                    results.append(
                        Detection(
                            label=label,
                            confidence=confidence,
                            bbox=(
                                float(raw_bbox[0]),
                                float(raw_bbox[1]),
                                float(raw_bbox[2]),
                                float(raw_bbox[3]),
                            ),
                        )
                    )
                return self._filter_detections(results)

            if (
                self.backend == "transformers"
                and self.hf_model is not None
                and self.hf_processor is not None
            ):
                if torch is None:
                    return []

                image_rgb = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
                caption = " . ".join(self.text_prompts) + " ."

                with torch.no_grad():
                    inputs = self.hf_processor(images=image_rgb, text=caption, return_tensors="pt")
                    outputs = self.hf_model(**inputs)

                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message=r"The key `labels` is will return integer ids.*",
                        category=FutureWarning,
                    )
                    parsed_results = self.hf_processor.post_process_grounded_object_detection(
                        outputs=outputs,
                        input_ids=inputs.input_ids,
                        threshold=self.confidence_threshold,
                        text_threshold=self.text_threshold,
                        target_sizes=[image_rgb.shape[:2]],
                    )

                if not parsed_results:
                    return []

                first = parsed_results[0]
                boxes = first.get("boxes", [])
                scores = first.get("scores", [])
                labels = first.get("text_labels", first.get("labels", []))

                results: list[Detection] = []
                for box, score, label in zip(boxes, scores, labels):
                    confidence = float(score.item() if hasattr(score, "item") else score)
                    mapped_label = self._map_detected_label(str(label))
                    bbox_values = box.tolist() if hasattr(box, "tolist") else box
                    bbox_tuple = (
                        float(bbox_values[0]),
                        float(bbox_values[1]),
                        float(bbox_values[2]),
                        float(bbox_values[3]),
                    )
                    results.append(
                        Detection(
                            label=mapped_label,
                            confidence=confidence,
                            bbox=bbox_tuple,
                        )
                    )
                return self._filter_detections(results)

            return []
        except Exception as exc:
            logger.warning("GroundingDINO inference failed; returning empty detections: %s", exc)
            return []

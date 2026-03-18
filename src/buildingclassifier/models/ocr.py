"""EasyOCR wrapper for text extraction."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from buildingclassifier.utils.logger import get_logger

logger = get_logger(__name__)

try:
    import easyocr

    EASYOCR_AVAILABLE = True
except Exception:
    easyocr = None
    EASYOCR_AVAILABLE = False


class OCREngine:
    """Extracts text from images."""

    NOISE_PATTERNS = [
        r"\bgoogle\b",
        r"\bmaps\b",
        r"\bstreet view\b",
        r"\b©\s*\d{4}\b",
        r"data\s*©",
    ]

    def __init__(self, languages: Sequence[str], min_confidence: float) -> None:
        self.languages = list(languages)
        self.min_confidence = float(min_confidence)
        self.reader = None
        self.noise_regex = re.compile("|".join(self.NOISE_PATTERNS), re.IGNORECASE)

        if not EASYOCR_AVAILABLE:
            logger.warning("EasyOCR unavailable. OCR output will be empty.")
            return

        try:
            reader_module = easyocr
            if reader_module is None:
                raise RuntimeError("EasyOCR module not loaded")
            self.reader = reader_module.Reader(self.languages, gpu=False)
            logger.info("EasyOCR initialized languages=%s", self.languages)
        except Exception as exc:
            logger.warning("EasyOCR initialization failed; OCR fallback active: %s", exc)
            self.reader = None

    @staticmethod
    def _clean_text(value: str) -> str:
        """Normalize spacing and whitespace."""
        return re.sub(r"\s+", " ", value).strip()

    def _filter_noise(self, text: str) -> bool:
        """Check if text is watermark noise to filter."""
        return bool(self.noise_regex.search(text))

    @staticmethod
    def _dedupe_text(items: list[str]) -> list[str]:
        """Remove duplicates while preserving order."""
        seen: set[str] = set()
        unique: list[str] = []
        for item in items:
            key = re.sub(r"[^a-z0-9]", "", item.lower())
            if not key or key in seen:
                continue
            seen.add(key)
            unique.append(item)
        return unique

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Enhance contrast for better OCR results."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        thresholded = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2,
        )
        return cv2.convertScaleAbs(thresholded, alpha=1.5, beta=30)

    def _image_variants(self, image_path: str | Path) -> list[np.ndarray]:
        """Create original and enhanced image variants."""
        image = cv2.imread(str(image_path))
        if image is None:
            return []

        height, width = image.shape[:2]
        max_dim = 640
        if max(height, width) > max_dim:
            scale = max_dim / max(height, width)
            image = cv2.resize(
                image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
            )

        return [image, self._preprocess_image(image)]

    def extract_text(self, image_path: str | Path) -> list[str]:
        """Extract OCR text lines from an image.

        Parameters
        ----------
        image_path:
            Path to the source image.

        Returns
        -------
        list[str]
            Deduplicated OCR text lines after noise filtering.
        """
        if self.reader is None:
            return []

        variants = self._image_variants(image_path)
        if not variants:
            logger.warning("OCR could not read image: %s", image_path)
            return []

        collected: list[str] = []
        try:
            for variant in variants:
                try:
                    outputs = self.reader.readtext(
                        variant,
                        detail=1,
                        paragraph=False,
                        decoder="greedy",
                    )
                except Exception:
                    continue

                for entry in outputs:
                    if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                        continue
                    text = self._clean_text(str(entry[1]))
                    confidence = float(entry[2])
                    if confidence < self.min_confidence:
                        continue
                    if len(text) < 2 or self._filter_noise(text):
                        continue
                    collected.append(text)
        except Exception as exc:
            logger.warning("OCR inference failed for %s: %s", image_path, exc)
            return []

        return self._dedupe_text(collected)

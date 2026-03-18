"""CLIP model wrapper for semantic scoring."""

from __future__ import annotations

from typing import Any, Sequence, cast

import cv2
import numpy as np

from buildingclassifier.types import ImageFeatures
from buildingclassifier.utils.logger import get_logger

logger = get_logger(__name__)

try:
    import open_clip
    import torch
    from PIL import Image

    OPENCLIP_AVAILABLE = True
except Exception:
    open_clip = None
    torch = None
    Image = None
    OPENCLIP_AVAILABLE = False


class CLIPModel:
    """CLIP model for scene, signage, and structure scoring."""

    SCENE_PROMPTS: dict[str, list[str]] = {
        "single_family": [
            "a single family detached house on a residential street",
            "a one or two storey home with a front yard and front door",
            "a suburban brick house with a pitched roof and lawn",
            "a residential bungalow with a front porch",
        ],
        "apartment_condo": [
            "a multi-storey apartment building with many units",
            "a residential condo building with repeated balconies",
            "a large multi-family housing complex",
            "an apartment block with rows of identical windows",
        ],
        "commercial": [
            "a purpose-built commercial retail building",
            "a storefront or office building on a commercial street",
            "a strip mall or retail plaza",
            "a commercial building with large display windows",
        ],
        "mixed_use": [
            "a residential house operating as a business",
            "a converted house with a business sign on it",
            "a house with a professional banner or sign mounted outside",
        ],
        "empty_land": [
            "an empty vacant lot with no buildings",
            "a grassy undeveloped parcel of land",
            "an overgrown empty lot between houses",
        ],
        "unknown": [
            "a street view image with no clear building visible",
            "a scene with heavily obstructed or unclear building type",
        ],
    }

    SIGNAGE_PROMPTS: dict[str, list[str]] = {
        "professional_signage": [
            "a building with a professional business sign or banner",
            "a house or building with an institutional sign mounted outside",
            "a property with a large commercial banner or advertisement",
            "a building facade with a business name and phone number displayed",
            "a house converted to a business with signage on the exterior",
        ],
        "residential_context": [
            "a plain residential house with no commercial signage",
            "a house facade with no signs or banners",
            "a quiet residential property with just a front door and windows",
        ],
    }

    STRUCTURE_PROMPTS: dict[str, list[str]] = {
        "multi_storey": [
            "a tall multi-storey building with many floors",
            "a building with three or more floors of windows",
        ],
        "single_storey": [
            "a single storey house or bungalow",
            "a low one-floor residential building",
        ],
        "residential_character": [
            "a building with clear residential character — front door, porch, lawn",
            "a detached family home with a yard",
        ],
        "commercial_character": [
            "a building with clear commercial character — large windows, signage",
            "a purpose-built commercial or retail structure",
        ],
    }

    def __init__(
        self,
        labels: Sequence[str],
        model_name: str,
        pretrained: str,
    ) -> None:
        self.labels = list(labels)
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = "cpu"
        self.model: object | None = None
        self.preprocess: object | None = None
        self.tokenizer: object | None = None

        if not OPENCLIP_AVAILABLE:
            logger.warning("OpenCLIP unavailable. Scene priors will fall back to uniform.")
            return

        try:
            if torch is None or open_clip is None:
                raise RuntimeError("OpenCLIP dependencies not importable")
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained
            )
            self.model = model.to(self.device)
            cast(object, self.model)
            self.preprocess = preprocess
            self.tokenizer = open_clip.get_tokenizer(model_name)
            if hasattr(self.model, "eval"):
                self.model.eval()
            logger.info(
                "CLIP initialized model=%s pretrained=%s device=%s",
                model_name,
                pretrained,
                self.device,
            )
        except Exception as exc:
            logger.warning("Failed to initialize CLIP; using uniform fallback: %s", exc)
            self.model = None
            self.preprocess = None
            self.tokenizer = None

    def _uniform_scores(self) -> dict[str, float]:
        """Return a uniform distribution over configured labels."""
        if not self.labels:
            return {}
        value = 1.0 / float(len(self.labels))
        return {label: value for label in self.labels}

    def _encode_image(self, image: np.ndarray) -> ImageFeatures:
        """Encode an image into CLIP embedding space."""
        if self.model is None or self.preprocess is None or Image is None or torch is None:
            return ImageFeatures(embedding=None)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        preprocess_fn = cast(object, self.preprocess)
        model = cast(object, self.model)

        try:
            tensor = preprocess_fn(pil_image).unsqueeze(0).to(self.device)  # type: ignore[operator]
            with torch.no_grad():
                features = model.encode_image(tensor)  # type: ignore[attr-defined]
                features = features / features.norm(dim=-1, keepdim=True)
            return ImageFeatures(embedding=features)
        except Exception as exc:
            logger.warning("CLIP image encoding failed; fallback will be used: %s", exc)
            return ImageFeatures(embedding=None)

    def _concept_scores(
        self,
        image_features: ImageFeatures,
        concept_prompts: dict[str, list[str]],
    ) -> dict[str, float]:
        """Compute raw concept similarity scores for one image embedding."""
        if (
            self.model is None
            or self.tokenizer is None
            or image_features.embedding is None
            or torch is None
        ):
            return {key: 0.0 for key in concept_prompts}

        all_prompts: list[str] = []
        index_by_concept: dict[str, list[int]] = {}
        for concept, prompts in concept_prompts.items():
            start = len(all_prompts)
            all_prompts.extend(prompts)
            index_by_concept[concept] = list(range(start, start + len(prompts)))

        tokenizer = cast(object, self.tokenizer)
        model = cast(object, self.model)

        try:
            tokens = tokenizer(all_prompts).to(self.device)  # type: ignore[operator]
            with torch.no_grad():
                prompt_features = model.encode_text(tokens)  # type: ignore[attr-defined]
                prompt_features = prompt_features / prompt_features.norm(dim=-1, keepdim=True)

                concept_keys: list[str] = []
                concept_vectors: list = []
                for concept, indices in index_by_concept.items():
                    vector = prompt_features[indices].mean(dim=0, keepdim=True)
                    vector = vector / vector.norm(dim=-1, keepdim=True)
                    concept_keys.append(concept)
                    concept_vectors.append(vector)

                if not concept_vectors:
                    return {key: 0.0 for key in concept_prompts}

                matrix = torch.cat(cast(list, concept_vectors), dim=0)
                embedding = cast(Any, image_features.embedding)
                matrix_any = cast(Any, matrix)
                sims = (embedding @ matrix_any.T).squeeze(0)
                values = sims.detach().cpu().numpy().tolist()

            return {key: float(value) for key, value in zip(concept_keys, values)}
        except Exception as exc:
            logger.warning("CLIP concept scoring failed; zeros returned: %s", exc)
            return {key: 0.0 for key in concept_prompts}

    def image_features(self, image: np.ndarray | None) -> ImageFeatures:
        """Encode image once for reuse across CLIP scoring calls.

        Parameters
        ----------
        image:
            Input image in BGR format.

        Returns
        -------
        ImageFeatures
            Encoded embedding container or empty embedding on failure.
        """
        if image is None:
            return ImageFeatures(embedding=None)
        return self._encode_image(image)

    def predict_scene(
        self,
        image: np.ndarray | None,
        image_features: ImageFeatures | None = None,
    ) -> dict[str, float]:
        """Predict scene prior distribution across target labels.

        Parameters
        ----------
        image:
            Input image in BGR format.
        image_features:
            Optional precomputed CLIP image features.

        Returns
        -------
        dict[str, float]
            Label score distribution summing to 1.0 when fallback is used.
        """
        if image is None and image_features is None:
            return self._uniform_scores()

        if self.model is None:
            logger.warning("CLIP model unavailable; returning uniform scene priors.")
            return self._uniform_scores()

        features = image_features
        if features is None and image is not None:
            features = self._encode_image(image)

        if features is None or features.embedding is None:
            logger.warning("CLIP features unavailable; returning uniform scene priors.")
            return self._uniform_scores()

        concept_prompts = {
            label: self.SCENE_PROMPTS.get(label, [f"a {label.replace('_', ' ')} building"])
            for label in self.labels
        }
        raw_scores = self._concept_scores(features, concept_prompts)

        total = sum(max(value, 0.0) for value in raw_scores.values())
        if total <= 0.0:
            return self._uniform_scores()

        return {key: float(max(value, 0.0) / total) for key, value in raw_scores.items()}

    def score_signage(
        self,
        image: np.ndarray | None,
        image_features: ImageFeatures | None = None,
    ) -> dict[str, float]:
        """Score signage intent from CLIP prompts.

        Parameters
        ----------
        image:
            Input image in BGR format.
        image_features:
            Optional precomputed CLIP image features.

        Returns
        -------
        dict[str, float]
            professional_signage, residential_context, and net_signage.
        """
        default = {
            "professional_signage": 0.0,
            "residential_context": 0.0,
            "net_signage": 0.0,
        }

        if image is None and image_features is None:
            return default
        if self.model is None:
            logger.warning("CLIP signage fallback used because model is unavailable.")
            return default

        features = image_features
        if features is None and image is not None:
            features = self._encode_image(image)
        if features is None or features.embedding is None:
            logger.warning("CLIP signage fallback used because encoding failed.")
            return default

        scores = self._concept_scores(features, self.SIGNAGE_PROMPTS)
        professional = float(scores.get("professional_signage", 0.0))
        residential = float(scores.get("residential_context", 0.0))
        return {
            "professional_signage": professional,
            "residential_context": residential,
            "net_signage": professional - residential,
        }

    def score_structure(
        self,
        image: np.ndarray | None,
        image_features: ImageFeatures | None = None,
    ) -> dict[str, float]:
        """Score building structure attributes with CLIP.

        Parameters
        ----------
        image:
            Input image in BGR format.
        image_features:
            Optional precomputed CLIP image features.

        Returns
        -------
        dict[str, float]
            multi_storey, single_storey, character scores, and net deltas.
        """
        default = {
            "multi_storey": 0.0,
            "single_storey": 0.0,
            "residential_character": 0.0,
            "commercial_character": 0.0,
            "net_residential": 0.0,
            "net_commercial": 0.0,
        }

        if image is None and image_features is None:
            return default
        if self.model is None:
            logger.warning("CLIP structure fallback used because model is unavailable.")
            return default

        features = image_features
        if features is None and image is not None:
            features = self._encode_image(image)
        if features is None or features.embedding is None:
            logger.warning("CLIP structure fallback used because encoding failed.")
            return default

        scores = self._concept_scores(features, self.STRUCTURE_PROMPTS)
        multi_storey = float(scores.get("multi_storey", 0.0))
        single_storey = float(scores.get("single_storey", 0.0))
        residential = float(scores.get("residential_character", 0.0))
        commercial = float(scores.get("commercial_character", 0.0))
        return {
            "multi_storey": multi_storey,
            "single_storey": single_storey,
            "residential_character": residential,
            "commercial_character": commercial,
            "net_residential": residential - commercial,
            "net_commercial": commercial - residential,
        }

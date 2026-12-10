"""
Inference wrapper for the trained Text + Image fusion model.

This module is intentionally separate from the existing CHEM GAT pipeline
so the new fusion model can be tested in the API without replacing the
existing scoring path immediately.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from model.text_image_fusion import TextImageFusionModel


ArrayLike = Union[
    Sequence[float],
    np.ndarray,
    torch.Tensor,
]


class TextImageFusionInference:
    """
    Load and run the trained Text + Image fusion checkpoint.

    The checkpoint contains:
        - model weights
        - model configuration
        - text scaler statistics
        - image scaler statistics
        - validation-selected threshold
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:

        default_path = os.path.join(
            "model",
            "checkpoints",
            "best_text_image_fusion.pt",
        )

        self.checkpoint_path = Path(
            checkpoint_path
            or os.environ.get(
                "CHEM_TEXT_IMAGE_FUSION_PATH",
                default_path,
            )
        )

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Text + Image fusion checkpoint not found: "
                f"{self.checkpoint_path}"
            )

        self.device = torch.device(
            device
            or (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        if not isinstance(checkpoint, dict):
            raise ValueError(
                "Unexpected fusion checkpoint format."
            )

        required_keys = {
            "model_state_dict",
            "model_config",
            "text_scaler_mean",
            "text_scaler_scale",
            "image_scaler_mean",
            "image_scaler_scale",
            "threshold",
        }

        missing = required_keys.difference(
            checkpoint.keys()
        )

        if missing:
            raise ValueError(
                "Fusion checkpoint is missing required fields: "
                + ", ".join(sorted(missing))
            )

        self.model = TextImageFusionModel(
            **checkpoint["model_config"]
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        self.text_mean = np.asarray(
            checkpoint["text_scaler_mean"],
            dtype=np.float32,
        )

        self.text_scale = np.asarray(
            checkpoint["text_scaler_scale"],
            dtype=np.float32,
        )

        self.image_mean = np.asarray(
            checkpoint["image_scaler_mean"],
            dtype=np.float32,
        )

        self.image_scale = np.asarray(
            checkpoint["image_scaler_scale"],
            dtype=np.float32,
        )

        self.threshold = float(
            checkpoint["threshold"]
        )

        self.best_epoch = int(
            checkpoint.get("best_epoch", 0)
        )

        self.best_val_auroc = float(
            checkpoint.get(
                "best_val_auroc",
                float("nan"),
            )
        )

        self._validate_scalers()

        print(
            "[CHEM][text_image_fusion] "
            f"Loaded checkpoint: {self.checkpoint_path}"
        )

        print(
            "[CHEM][text_image_fusion] "
            f"Device={self.device} "
            f"threshold={self.threshold:.4f} "
            f"best_epoch={self.best_epoch} "
            f"val_AUROC={self.best_val_auroc:.4f}"
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_scalers(self) -> None:
        """Validate the saved scaler dimensions."""

        expected_shape = (768,)

        for name, value in (
            ("text_mean", self.text_mean),
            ("text_scale", self.text_scale),
            ("image_mean", self.image_mean),
            ("image_scale", self.image_scale),
        ):
            if value.shape != expected_shape:
                raise ValueError(
                    f"{name} must have shape {expected_shape}, "
                    f"got {value.shape}"
                )

            if not np.all(np.isfinite(value)):
                raise ValueError(
                    f"{name} contains non-finite values."
                )

        if np.any(self.text_scale == 0):
            raise ValueError(
                "Text scaler contains zero scale values."
            )

        if np.any(self.image_scale == 0):
            raise ValueError(
                "Image scaler contains zero scale values."
            )

    @staticmethod
    def _to_numpy(
        value: ArrayLike,
        name: str,
    ) -> np.ndarray:
        """Convert one embedding to a float32 NumPy array."""

        if isinstance(value, torch.Tensor):
            array = (
                value.detach()
                .cpu()
                .numpy()
            )
        else:
            array = np.asarray(
                value,
                dtype=np.float32,
            )

        array = np.asarray(
            array,
            dtype=np.float32,
        ).reshape(-1)

        if array.shape != (768,):
            raise ValueError(
                f"{name} embedding must contain exactly "
                f"768 values, got {array.shape}"
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"{name} embedding contains "
                "non-finite values."
            )

        return array

    # ------------------------------------------------------------------
    # Core prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        text_embedding: ArrayLike,
        image_embedding: ArrayLike,
    ) -> Dict[str, Any]:
        """
        Predict harm from one text embedding and one image embedding.

        Returns:
            Dictionary containing safe probability, harmful probability,
            threshold and verdict.
        """

        text = self._to_numpy(
            text_embedding,
            "Text",
        )

        image = self._to_numpy(
            image_embedding,
            "Image",
        )

        # IMPORTANT:
        # These transformations use statistics saved from TRAINING ONLY.
        text = (
            text - self.text_mean
        ) / self.text_scale

        image = (
            image - self.image_mean
        ) / self.image_scale

        text_tensor = torch.from_numpy(
            text
        ).unsqueeze(0).to(self.device)

        image_tensor = torch.from_numpy(
            image
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():

            logits = self.model(
                text_tensor,
                image_tensor,
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )[0]

        safe_probability = float(
            probabilities[0].item()
        )

        harmful_probability = float(
            probabilities[1].item()
        )

        verdict = (
            "HARMFUL"
            if harmful_probability >= self.threshold
            else "SAFE"
        )

        return {
            "harm_score": harmful_probability,
            "safe_probability": safe_probability,
            "harmful_probability": harmful_probability,
            "threshold": self.threshold,
            "verdict": verdict,
        }

    # ------------------------------------------------------------------
    # Encoder-result helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_base_element(
        elements: List[Dict[str, Any]],
        modality: str,
    ) -> Dict[str, Any]:
        """
        Find the base modality element.

        The encoders create:
            base element -> no policy_category
            derived element -> policy_category present

        This remains valid even after API re-indexing changes element IDs.
        """

        candidates = [
            element
            for element in elements
            if element.get("modality") == modality
            and "policy_category" not in element
        ]

        if not candidates:
            raise ValueError(
                f"Base {modality} element was not found."
            )

        return candidates[0]

    def predict_from_encoder_results(
        self,
        text_result: Dict[str, Any],
        image_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Run fusion inference directly from TextEncoder and ImageEncoder
        result dictionaries.
        """

        text_elements = text_result.get(
            "elements",
            [],
        )

        image_elements = image_result.get(
            "elements",
            [],
        )

        if not text_elements:
            raise ValueError(
                "Text encoder returned no elements."
            )

        if not image_elements:
            raise ValueError(
                "Image encoder returned no elements."
            )

        text_base = self._find_base_element(
            text_elements,
            "text",
        )

        image_base = self._find_base_element(
            image_elements,
            "image",
        )

        if "embedding" not in text_base:
            raise ValueError(
                "Base text element has no embedding."
            )

        if "embedding" not in image_base:
            raise ValueError(
                "Base image element has no embedding."
            )

        return self.predict(
            text_base["embedding"],
            image_base["embedding"],
        )


if __name__ == "__main__":

    # Local checkpoint smoke test.
    inference = TextImageFusionInference()

    text = np.zeros(
        768,
        dtype=np.float32,
    )

    image = np.zeros(
        768,
        dtype=np.float32,
    )

    result = inference.predict(
        text,
        image,
    )

    print()
    print("SMOKE TEST RESULT")
    print(result)
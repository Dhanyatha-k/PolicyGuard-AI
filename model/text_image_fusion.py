"""
Proper Text + Image fusion model for CHEM.

This model intentionally uses only:
    - text_0  -> base text representation
    - image_0 -> base image representation

Derived policy-category nodes are NOT treated as additional image inputs.
This prevents duplicated image information from dominating the fusion model.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


class TextImageFusionModel(nn.Module):
    """
    Separate Text + Image fusion classifier.

    Input:
        text_x  : [batch, 768]
        image_x : [batch, 768]

    Output:
        logits  : [batch, 2]

    Classes:
        0 = safe
        1 = harmful
    """

    def __init__(
        self,
        input_dim: int = 768,
        projection_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.30,
        num_classes: int = 2,
    ) -> None:
        super().__init__()

        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if projection_dim <= 0:
            raise ValueError("projection_dim must be positive.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        self.input_dim = input_dim
        self.projection_dim = projection_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.num_classes = num_classes

        # ---------------------------------------------------------
        # Separate text encoder/projection
        # ---------------------------------------------------------
        self.text_projection = nn.Sequential(
            nn.Linear(input_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ---------------------------------------------------------
        # Separate image encoder/projection
        # ---------------------------------------------------------
        self.image_projection = nn.Sequential(
            nn.Linear(input_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ---------------------------------------------------------
        # Gating mechanism
        # Learns how much information to use from each modality.
        # ---------------------------------------------------------
        self.gate = nn.Sequential(
            nn.Linear(projection_dim * 2, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, projection_dim),
            nn.Sigmoid(),
        )

        # ---------------------------------------------------------
        # Fusion representation
        #
        # [text, image, text*image, |text-image|]
        #
        # The interaction terms help the model capture cases where
        # harm emerges from the combination of otherwise mild inputs.
        # ---------------------------------------------------------
        fusion_input_dim = projection_dim * 4

        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ---------------------------------------------------------
        # Final classifier
        # ---------------------------------------------------------
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Use stable initialization for the newly trained model."""

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        text_x: Tensor,
        image_x: Tensor,
    ) -> Tensor:
        """
        Forward pass.

        Args:
            text_x:
                Tensor with shape [batch, 768]

            image_x:
                Tensor with shape [batch, 768]

        Returns:
            logits:
                Tensor with shape [batch, 2]
        """

        if text_x.ndim != 2:
            raise ValueError(
                f"text_x must have shape [batch, features], "
                f"got {tuple(text_x.shape)}"
            )

        if image_x.ndim != 2:
            raise ValueError(
                f"image_x must have shape [batch, features], "
                f"got {tuple(image_x.shape)}"
            )

        if text_x.shape[0] != image_x.shape[0]:
            raise ValueError(
                "Text and image batch sizes must match. "
                f"Got {text_x.shape[0]} and {image_x.shape[0]}."
            )

        if text_x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected text feature dimension {self.input_dim}, "
                f"got {text_x.shape[1]}."
            )

        if image_x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected image feature dimension {self.input_dim}, "
                f"got {image_x.shape[1]}."
            )

        # ---------------------------------------------------------
        # Keep modalities separate initially
        # ---------------------------------------------------------
        text_repr = self.text_projection(text_x)
        image_repr = self.image_projection(image_x)

        # ---------------------------------------------------------
        # Learn modality weighting
        # ---------------------------------------------------------
        combined = torch.cat([text_repr, image_repr], dim=-1)
        gate = self.gate(combined)

        gated_text = gate * text_repr
        gated_image = (1.0 - gate) * image_repr

        # ---------------------------------------------------------
        # Explicit cross-modal interactions
        # ---------------------------------------------------------
        interaction = gated_text * gated_image
        difference = torch.abs(gated_text - gated_image)

        fused = torch.cat(
            [
                gated_text,
                gated_image,
                interaction,
                difference,
            ],
            dim=-1,
        )

        fused = self.fusion(fused)

        logits = self.classifier(fused)

        return logits


def extract_text_image_features(graph) -> tuple[Tensor, Tensor]:
    """
    Extract only the base text and base image nodes from a cached
    PyTorch Geometric graph.

    The cache stores metadata in graph.node_meta.

    Returns:
        text_feature  : [768]
        image_feature : [768]
    """

    if not hasattr(graph, "x"):
        raise ValueError("Graph does not contain node features 'x'.")

    if not hasattr(graph, "node_meta"):
        raise ValueError("Graph does not contain 'node_meta'.")

    text_index: Optional[int] = None
    image_index: Optional[int] = None

    for meta in graph.node_meta:
        node_id = meta.get("id")

        if node_id == "text_0":
            text_index = int(meta["index"])

        elif node_id == "image_0":
            image_index = int(meta["index"])

    if text_index is None:
        raise ValueError("Base text node 'text_0' was not found.")

    if image_index is None:
        raise ValueError("Base image node 'image_0' was not found.")

    text_feature = graph.x[text_index].float()
    image_feature = graph.x[image_index].float()

    if text_feature.numel() != 768:
        raise ValueError(
            f"Expected text feature size 768, "
            f"got {text_feature.numel()}."
        )

    if image_feature.numel() != 768:
        raise ValueError(
            f"Expected image feature size 768, "
            f"got {image_feature.numel()}."
        )

    return text_feature, image_feature


def get_model_parameter_count(model: nn.Module) -> int:
    """Return number of trainable parameters."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


if __name__ == "__main__":
    # Small local smoke test.
    model = TextImageFusionModel()

    batch_size = 4

    text = torch.randn(batch_size, 768)
    image = torch.randn(batch_size, 768)

    logits = model(text, image)

    print("Text shape :", text.shape)
    print("Image shape:", image.shape)
    print("Logits shape:", logits.shape)
    print("Trainable parameters:", get_model_parameter_count(model))

"""CHEM v7 Edge-Type-Aware Graph Attention Network."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool


# Architecture configuration
GAT_IN_CHANNELS = 768
GAT_HIDDEN_CHANNELS = 128
GAT_HEADS = 4
GAT_NUM_CLASSES = 2
GAT_DROPOUT = 0.3

NUM_EDGE_TYPES = 5
EDGE_EMBEDDING_DIM = 16


def _embedding_dim_from_config() -> Optional[int]:
    """Read node embedding dimension from policy configuration."""
    try:
        from utils.config import load_policy_config
        return int(load_policy_config().get("meta", {}).get("embedding_dim"))
    except Exception:
        return None


class CHEMGraphAttentionNetwork(nn.Module):
    """Edge-type-aware GAT for CHEM graph classification."""

    def __init__(
        self,
        in_channels: int = GAT_IN_CHANNELS,
        hidden_channels: int = GAT_HIDDEN_CHANNELS,
        heads: int = GAT_HEADS,
        num_classes: int = GAT_NUM_CLASSES,
        dropout: float = GAT_DROPOUT,
        num_edge_types: int = NUM_EDGE_TYPES,
        edge_embedding_dim: int = EDGE_EMBEDDING_DIM,
    ) -> None:
        super().__init__()

        configured = _embedding_dim_from_config()
        if configured is not None and configured != in_channels:
            raise ValueError(
                f"GAT in_channels ({in_channels}) does not match "
                f"policy_config embedding_dim ({configured})."
            )

        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.heads = int(heads)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)
        self.num_edge_types = int(num_edge_types)
        self.edge_embedding_dim = int(edge_embedding_dim)

        # Convert the five discrete relationship types into vectors.
        self.edge_embedding = nn.Embedding(
            self.num_edge_types,
            self.edge_embedding_dim,
        )

        # First edge-aware attention layer.
        self.gat1 = GATConv(
            in_channels=self.in_channels,
            out_channels=self.hidden_channels,
            heads=self.heads,
            concat=True,
            dropout=self.dropout,
            edge_dim=self.edge_embedding_dim,
            fill_value="mean",
        )

        # Second layer preserves a useful hidden representation.
        self.gat2 = GATConv(
            in_channels=self.hidden_channels * self.heads,
            out_channels=self.hidden_channels,
            heads=1,
            concat=False,
            dropout=self.dropout,
            edge_dim=self.edge_embedding_dim,
            fill_value="mean",
        )

        # Mean + max pooling gives 256 graph-level features.
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_channels * 2, 128),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(128, self.num_classes),
        )

    def _prepare_edge_attr(
        self,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        """Validate edge IDs and convert them to edge feature vectors."""

        num_edges = edge_index.size(1)

        if edge_type is None:
            edge_type = torch.zeros(
                num_edges,
                dtype=torch.long,
                device=device,
            )
        else:
            edge_type = edge_type.to(device=device, dtype=torch.long).view(-1)

        if edge_type.numel() != num_edges:
            raise ValueError(
                f"Expected {num_edges} edge types, got {edge_type.numel()}."
            )

        if edge_type.numel() > 0:
            if torch.any(edge_type < 0) or torch.any(
                edge_type >= self.num_edge_types
            ):
                raise ValueError(
                    f"Edge type IDs must be between 0 and "
                    f"{self.num_edge_types - 1}."
                )

        return self.edge_embedding(edge_type)

    def _encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Run both graph attention layers."""

        h = self.gat1(x, edge_index, edge_attr=edge_attr)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = self.gat2(h, edge_index, edge_attr=edge_attr)
        h = F.elu(h)

        return h

    def _classify(
        self,
        h: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """Pool node features and produce graph-level log probabilities."""

        mean_features = global_mean_pool(h, batch)
        max_features = global_max_pool(h, batch)

        graph_features = torch.cat(
            [mean_features, max_features],
            dim=1,
        )

        logits = self.classifier(graph_features)
        return F.log_softmax(logits, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return graph-level log probabilities."""

        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        edge_attr = self._prepare_edge_attr(
            edge_index,
            edge_type,
            x.device,
        )

        h = self._encode(x, edge_index, edge_attr)
        return self._classify(h, batch)

    def get_attention_weights(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        edge_type: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Return predictions and attention coefficients from both layers."""

        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        edge_attr = self._prepare_edge_attr(
            edge_index,
            edge_type,
            x.device,
        )

        h, (edge_index_1, alpha_1) = self.gat1(
            x,
            edge_index,
            edge_attr=edge_attr,
            return_attention_weights=True,
        )

        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h, (edge_index_2, alpha_2) = self.gat2(
            h,
            edge_index,
            edge_attr=edge_attr,
            return_attention_weights=True,
        )

        h = F.elu(h)
        log_probs = self._classify(h, batch)

        return {
            "log_probs": log_probs,
            "layer1": {
                "edge_index": edge_index_1,
                "alpha": alpha_1,
            },
            "layer2": {
                "edge_index": edge_index_2,
                "alpha": alpha_2,
            },
        }

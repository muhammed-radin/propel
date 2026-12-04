"""Schema descriptor encoder and field-query construction (M3)."""

from __future__ import annotations

import torch
from torch import nn

TYPE_IDS = {"enum": 0, "bool": 1, "number": 2}


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the last non-feature dimension, ignoring masked positions."""
    weights = mask.to(x.dtype).unsqueeze(-1)
    total = (x * weights).sum(dim=-2)
    count = weights.sum(dim=-2).clamp(min=1.0)
    return total / count


class SchemaEncoder(nn.Module):
    def __init__(self, d_model: int = 128, max_fields: int = 64) -> None:
        super().__init__()
        self.max_fields = max_fields
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.type_embedding = nn.Embedding(3, d_model)
        self.field_index_embedding = nn.Embedding(max_fields, d_model)

    def forward(
        self,
        *,
        descriptor_ids: torch.Tensor,
        descriptor_mask: torch.Tensor,
        option_ids: torch.Tensor,
        option_mask: torch.Tensor,
        field_types: torch.Tensor,
        field_indices: torch.Tensor,
        token_embedding: nn.Embedding,
        position_embedding: nn.Embedding,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, fields, desc_len = descriptor_ids.shape
        positions = torch.arange(
            desc_len, device=descriptor_ids.device
        ).unsqueeze(0).unsqueeze(0)
        desc = token_embedding(descriptor_ids) + position_embedding(positions)
        pooled = masked_mean(desc, descriptor_mask)
        pooled = self.norm(self.proj(pooled))

        type_ids = field_types.clamp(0, 2)
        index_ids = field_indices.clamp(0, self.max_fields - 1)
        queries = (
            pooled
            + self.type_embedding(type_ids)
            + self.field_index_embedding(index_ids)
        )

        option_len = option_ids.shape[-1]
        opt_positions = torch.arange(
            option_len, device=option_ids.device
        ).unsqueeze(0).unsqueeze(0).unsqueeze(0)
        option_embeddings = token_embedding(option_ids) + position_embedding(
            opt_positions
        )
        option_embeddings = masked_mean(option_embeddings, option_mask)
        return queries, option_embeddings

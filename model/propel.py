"""End-to-end PyTorch Propel model (M3)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .encoder import TextEncoder
from .heads import BoolHead, EnumHead, NumberHead
from .schema_encoder import SchemaEncoder


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ffn_dim: int = 512
    dropout: float = 0.1
    max_seq_len: int = 128
    max_fields: int = 64
    field_index_cap: int = 63


class PropelModel(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config

        self.token_embedding = nn.Embedding(
            cfg.vocab_size, cfg.d_model, padding_idx=0
        )
        self.position_embedding = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.text_encoder = TextEncoder(
            cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.ffn_dim, cfg.dropout
        )
        self.schema_encoder = SchemaEncoder(cfg.d_model, cfg.max_fields)
        self.cross_attn = nn.MultiheadAttention(
            cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(cfg.d_model)
        self.cross_dropout = nn.Dropout(cfg.dropout)
        self.enum_head = EnumHead(cfg.d_model)
        self.bool_head = BoolHead(cfg.d_model)
        self.number_head = NumberHead(cfg.d_model)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(
                module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(
                module.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
            )
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        *,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        descriptor_ids: torch.Tensor,
        descriptor_mask: torch.Tensor,
        option_ids: torch.Tensor,
        option_mask: torch.Tensor,
        field_types: torch.Tensor,
        field_indices: torch.Tensor,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        seq_len = prompt_ids.shape[1]
        positions = torch.arange(seq_len, device=prompt_ids.device).unsqueeze(0)
        x = self.token_embedding(prompt_ids) + self.position_embedding(positions)
        padding_mask = ~prompt_mask
        memory = self.text_encoder(x, padding_mask)

        queries, option_embeddings = self.schema_encoder(
            descriptor_ids=descriptor_ids,
            descriptor_mask=descriptor_mask,
            option_ids=option_ids,
            option_mask=option_mask,
            field_types=field_types,
            field_indices=field_indices,
            token_embedding=self.token_embedding,
            position_embedding=self.position_embedding,
        )
        attended, _ = self.cross_attn(
            queries,
            memory,
            memory,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        queries = self.cross_norm(queries + self.cross_dropout(attended))

        enum_logits = self.enum_head(queries, option_embeddings)
        option_valid = option_mask.any(dim=-1)
        enum_logits = enum_logits.masked_fill(~option_valid, -1e9)
        num_mu, num_log_sigma, num_int_logits = self.number_head(queries)
        return {
            "enum_logits": enum_logits,
            "bool_logits": self.bool_head(queries),
            "num_mu": num_mu,
            "num_log_sigma": num_log_sigma,
            "num_int_logits": num_int_logits,
        }

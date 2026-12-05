"""Typed output heads (M3)."""

from __future__ import annotations

import math

import torch
from torch import nn


class EnumHead(nn.Module):
    """Order-invariant enum classifier over option text embeddings."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.scale = math.sqrt(d_model)

    def forward(
        self, queries: torch.Tensor, option_embeddings: torch.Tensor
    ) -> torch.Tensor:
        q = self.wq(queries)
        o = self.wo(option_embeddings)
        return torch.einsum("bfd,bfod->bfo", q, o) / self.scale


class BoolHead(nn.Module):
    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, 1)

    def forward(self, queries: torch.Tensor) -> torch.Tensor:
        return self.linear(queries).squeeze(-1)


class NumberHead(nn.Module):
    """Gaussian head plus a 64-bin integer classifier.

    Snake number fields are integer coordinates in ``[0, 63]``.  Pure
    regression is prone to off-by-one rounding errors near bin boundaries, so
    the head also exposes a discrete distribution over integer bins.  The
    Gaussian ``mu``/``log_sigma`` path remains the fallback for float fields
    and for integer fields outside the 64-bin range.
    """

    def __init__(self, d_model: int = 128, int_bins: int = 64) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, 2)
        self.int_bins = int_bins
        self.int_classifier = nn.Linear(d_model, int_bins)

    def forward(
        self, queries: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_sigma = self.linear(queries).unbind(-1)
        int_logits = self.int_classifier(queries)
        return mu, log_sigma.clamp(-7.0, 5.0), int_logits

"""Masked typed losses and metrics (M3)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def typed_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    number_loss: str = "gaussian",
    number_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Mean over present fields, with the type-appropriate loss per field."""
    valid = batch["field_mask"]
    types = batch["field_types"]

    enum_logits = outputs["enum_logits"]
    enum_targets = batch["enum_targets"]
    enum_loss = F.cross_entropy(
        enum_logits.reshape(-1, enum_logits.shape[-1]),
        enum_targets.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).reshape_as(enum_targets)

    bool_loss = F.binary_cross_entropy_with_logits(
        outputs["bool_logits"], batch["bool_targets"], reduction="none"
    )

    mu = outputs["num_mu"]
    log_sigma = outputs["num_log_sigma"]
    z = batch["num_targets"]
    if number_loss == "gaussian":
        num_loss = 0.5 * (
            2.0 * log_sigma + (mu - z).pow(2) * torch.exp(-2.0 * log_sigma)
        )
    elif number_loss == "huber":
        # Allowed fallback from the architecture spec when Gaussian NLL is
        # unstable: robust regression on mu plus a small log-sigma penalty.
        num_loss = F.smooth_l1_loss(mu, z, reduction="none", beta=0.05)
        num_loss = num_loss + 0.01 * log_sigma.pow(2)
    elif number_loss == "mse":
        num_loss = (mu - z).pow(2) + 0.01 * log_sigma.pow(2)
    else:
        raise ValueError(f"unknown number loss {number_loss!r}")

    int_logits = outputs.get("num_int_logits")
    if int_logits is not None:
        int_loss = F.cross_entropy(
            int_logits.reshape(-1, int_logits.shape[-1]),
            batch["int_targets"].reshape(-1),
            reduction="none",
            ignore_index=-100,
        ).reshape_as(batch["int_targets"])
        num_loss = torch.where(
            batch["int_classifiable"], int_loss, num_loss
        )
    num_loss = num_loss * number_weight

    field_loss = torch.where(types == 0, enum_loss, num_loss)
    field_loss = torch.where(types == 1, bool_loss, field_loss)
    total = (field_loss * valid).sum() / valid.sum().clamp(min=1)
    return total, {
        "enum": (enum_loss * valid * (types == 0)).sum().detach(),
        "bool": (bool_loss * valid * (types == 1)).sum().detach(),
        "number": (num_loss * valid * (types == 2)).sum().detach(),
    }


@torch.no_grad()
def typed_metrics(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> dict[str, float]:
    valid = batch["field_mask"]
    types = batch["field_types"]

    enum_mask = valid & (types == 0)
    enum_pred = outputs["enum_logits"].argmax(-1)
    enum_correct = (enum_pred == batch["enum_targets"]) & enum_mask

    bool_mask = valid & (types == 1)
    bool_pred = outputs["bool_logits"] > 0
    bool_target = batch["bool_targets"] > 0.5
    bool_correct = (bool_pred == bool_target) & bool_mask

    num_mask = valid & (types == 2)
    low = batch["num_min"]
    high = batch["num_max"]
    span = (high - low).clamp(min=1e-9)
    target_value = batch["num_targets"] * span + low
    pred_value = outputs["num_mu"] * span + low
    int_logits = outputs.get("num_int_logits")
    if int_logits is not None:
        int_pred = int_logits.argmax(-1).to(pred_value.dtype) + low
        int_pred = int_pred.clamp(min=low, max=high)
        pred_value = torch.where(
            batch["int_classifiable"], int_pred, pred_value
        )
    if bool(batch["num_is_int"].any()):
        rounded = pred_value.round()
        pred_value = torch.where(batch["num_is_int"], rounded, pred_value)
    num_error = (pred_value - target_value).abs()
    num_correct = (num_error < 0.5) & num_mask

    correct = torch.where(
        types == 0, enum_correct, torch.where(types == 1, bool_correct, num_correct)
    )
    # Padded field slots are not present and must be ignored; otherwise every
    # row with a variable field count would be marked wrong.
    all_correct = (~valid | correct).all(dim=1)

    def ratio(mask: torch.Tensor, hits: torch.Tensor) -> float:
        count = mask.sum().item()
        return float(hits[mask].float().mean().item()) if count else 0.0

    return {
        "enum_accuracy": ratio(enum_mask, enum_correct),
        "bool_accuracy": ratio(bool_mask, bool_correct),
        "number_accuracy": ratio(num_mask, num_correct),
        "field_accuracy": ratio(valid, correct),
        "all_fields_accuracy": float(all_correct.float().mean().item()),
        "number_mae": float(num_error[num_mask].mean().item())
        if num_mask.any()
        else 0.0,
        "fields": int(valid.sum().item()),
    }

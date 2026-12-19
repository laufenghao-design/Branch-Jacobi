"""Exact detached D-PACE position weighting used by the prior loss ablation."""

from __future__ import annotations

import torch


def compute_dpace_weights(
    target_probability: torch.Tensor,
    binary_mask: torch.Tensor,
    *,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Return detached D-PACE suffix-value weights for independent blocks.

    Both inputs must be shaped ``[batch, blocks, block_size]``. Invalid
    positions are multiplicative no-ops and are removed again by the caller's
    binary mask. This is the exact ``loss_type='dpace'`` formula retained from
    the earlier A/B/C loss experiment.
    """

    if type(alpha) is not float or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be a float in [0, 1]")
    if target_probability.shape != binary_mask.shape:
        raise ValueError("target probability and binary mask shapes differ")
    if target_probability.ndim != 3:
        raise ValueError("D-PACE inputs must have [batch, blocks, positions]")

    probability = target_probability.detach().float()
    mask = (binary_mask.detach() > 0.5).to(dtype=probability.dtype)
    smooth = (1.0 - alpha) * probability + alpha
    smooth = torch.where(mask > 0.5, smooth, torch.ones_like(smooth))
    prefix = torch.cumprod(smooth, dim=-1)
    suffix_value = torch.flip(
        torch.cumsum(
            torch.flip(prefix * mask, dims=(-1,)),
            dim=-1,
        ),
        dims=(-1,),
    )
    return suffix_value.detach()


__all__ = ["compute_dpace_weights"]

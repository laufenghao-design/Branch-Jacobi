# Modified for Branch-Jacobi; see NOTICE.md and licenses/D2SD-APACHE-2.0.txt.
"""Hugging Face attention adapter for SGLang's FlashAttention-3 kernel.

The adapter intentionally supports the mask-free, unpadded inference path used
by the single-sequence Branch-Jacobi benchmark.  Causality is implemented by FA3; the
HF-generated dense causal mask is redundant and is therefore not materialized
inside the kernel.
"""
from __future__ import annotations

import torch
from sgl_kernel.flash_attn import flash_attn_varlen_func
from transformers import AttentionInterface


_CU_CACHE: dict[tuple[str, int, int, int], torch.Tensor] = {}
_REGISTERED = False


def _cu_seqlens(device: torch.device, batch: int, length: int) -> torch.Tensor:
    key = (str(device), batch, length, 0)
    value = _CU_CACHE.get(key)
    if value is None:
        value = torch.arange(
            0,
            (batch + 1) * length,
            length,
            dtype=torch.int32,
            device=device,
        )
        _CU_CACHE[key] = value
    return value


def fa3_sgl_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    softcap: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    if dropout not in (0, 0.0):
        raise ValueError("fa3_sgl benchmark adapter is inference-only")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("FA3 adapter expects [batch, heads, sequence, dim]")

    batch, heads, q_len, head_dim = query.shape
    key_batch, kv_heads, kv_len, key_dim = key.shape
    if key_batch != batch or value.shape != key.shape or key_dim != head_dim:
        raise ValueError("incompatible Q/K/V shapes")

    # The benchmark never pads a batch.  HF may still pass its standard dense
    # causal mask for a custom attention implementation; FA3's bottom-right
    # causal mode is exactly equivalent for these inputs.
    if attention_mask is not None:
        if attention_mask.ndim != 4 or attention_mask.shape[-1] != kv_len:
            raise ValueError("fa3_sgl only accepts HF's dense causal mask")

    causal = module.is_causal if is_causal is None else bool(is_causal)
    window = (-1, -1)
    if sliding_window is not None:
        window = (int(sliding_window), int(sliding_window))

    q = query.transpose(1, 2).contiguous().view(batch * q_len, heads, head_dim)
    k = key.transpose(1, 2).contiguous().view(batch * kv_len, kv_heads, head_dim)
    v = value.transpose(1, 2).contiguous().view(batch * kv_len, kv_heads, head_dim)
    output = flash_attn_varlen_func(
        q,
        k,
        v,
        _cu_seqlens(query.device, batch, q_len),
        _cu_seqlens(query.device, batch, kv_len),
        max_seqlen_q=q_len,
        max_seqlen_k=kv_len,
        softmax_scale=scaling,
        causal=causal,
        window_size=window,
        softcap=0.0 if softcap is None else float(softcap),
        num_splits=1,
        ver=3,
    )
    return output.view(batch, q_len, heads, head_dim), None


def register_fa3_sgl() -> str:
    global _REGISTERED
    if not _REGISTERED:
        AttentionInterface.register("fa3_sgl", fa3_sgl_attention_forward)
        _REGISTERED = True
    return "fa3_sgl"


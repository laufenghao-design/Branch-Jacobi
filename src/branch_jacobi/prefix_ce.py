"""Exact no-answer-leak prefix CE for Branch Jacobi moving anchors.

The historical C loss created one independent causal query for every token
revealed by a moving anchor.  This module constructs the exact union of those
query graphs while deduplicating their common causal content spines.  The
optimization changes neither a loss term nor a gradient and adds no parameter
to the official DFlash draft model.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from branch_jacobi.root_only import create_block_mask


CONTENT_NODE = 0
QUERY_NODE = 1
PADDING_NODE = 2


def _distributed_maximum(value: int, device: torch.device) -> int:
    if not (dist.is_available() and dist.is_initialized()):
        return value
    maximum = torch.tensor(value, dtype=torch.long, device=device)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    return int(maximum.item())


def _sequence_graph(
    keep: list[bool],
    prefix_lengths: list[int],
) -> Tuple[list[int], list[int], list[int], list[int]]:
    """Return source, logical position, kind, and query-node indices."""

    sources: list[int] = []
    logical: list[int] = []
    kinds: list[int] = []
    queries: list[int] = []
    for source_block, (is_valid, raw_length) in enumerate(
        zip(keep, prefix_lengths)
    ):
        prefix_length = int(raw_length)
        if not is_valid or prefix_length == 0:
            continue
        if not 0 < prefix_length:
            raise ValueError("prefix length must be non-negative")

        # Query i predicts input offset i from [root, y1, ..., y{i-1}].
        # Only positions 0..k-1 are shared content nodes; y_k is a target,
        # never an input, in the last query.
        for position in range(prefix_length):
            sources.append(source_block)
            logical.append(position)
            kinds.append(CONTENT_NODE)
        for position in range(1, prefix_length + 1):
            queries.append(len(sources))
            sources.append(source_block)
            logical.append(position)
            kinds.append(QUERY_NODE)
    return sources, logical, kinds, queries


def _create_flex_mask(
    *,
    node_sources: torch.Tensor,
    node_logical: torch.Tensor,
    node_kinds: torch.Tensor,
    node_valid: torch.Tensor,
    node_anchors: torch.Tensor,
    context_length: int,
):
    if create_block_mask is None:
        raise RuntimeError("Flex Attention is unavailable")
    draft_length = node_sources.shape[1]

    def mask_mod(batch, head, query_index, kv_index):
        del head
        query_valid = node_valid[batch, query_index]
        is_context = kv_index < context_length
        context_visible = (
            query_valid
            & is_context
            & (kv_index < node_anchors[batch, query_index])
        )

        is_draft = kv_index >= context_length
        kv_node = (kv_index - context_length).clamp(
            min=0, max=draft_length - 1
        )
        same_source = (
            node_sources[batch, query_index]
            == node_sources[batch, kv_node]
        )
        query_kind = node_kinds[batch, query_index]
        kv_kind = node_kinds[batch, kv_node]
        query_position = node_logical[batch, query_index]
        kv_position = node_logical[batch, kv_node]
        self_edge = is_draft & (kv_node == query_index)

        content_path = (
            query_valid
            & is_draft
            & same_source
            & (query_kind == CONTENT_NODE)
            & (kv_kind == CONTENT_NODE)
            & (kv_position <= query_position)
        )
        query_path = (
            query_valid
            & is_draft
            & same_source
            & (query_kind == QUERY_NODE)
            & (
                ((kv_kind == CONTENT_NODE) & (kv_position < query_position))
                | self_edge
            )
        )
        padding_self = (~query_valid) & self_edge
        return context_visible | content_path | query_path | padding_self

    return create_block_mask(
        mask_mod,
        B=node_sources.shape[0],
        H=None,
        Q_LEN=draft_length,
        KV_LEN=context_length + draft_length,
        device=node_sources.device,
    )


def _create_dense_mask(
    *,
    node_sources: torch.Tensor,
    node_logical: torch.Tensor,
    node_kinds: torch.Tensor,
    node_valid: torch.Tensor,
    node_anchors: torch.Tensor,
    context_length: int,
    backend: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dense equivalent used only by CPU contract tests."""

    batch_size, draft_length = node_sources.shape
    device = node_sources.device
    query_valid = node_valid[:, :, None]
    context_indices = torch.arange(context_length, device=device)[None, None, :]
    context_visible = query_valid & (
        context_indices < node_anchors[:, :, None]
    )

    q_source = node_sources[:, :, None]
    kv_source = node_sources[:, None, :]
    q_logical = node_logical[:, :, None]
    kv_logical = node_logical[:, None, :]
    q_kind = node_kinds[:, :, None]
    kv_kind = node_kinds[:, None, :]
    same_source = q_source == kv_source
    identity = torch.eye(
        draft_length, dtype=torch.bool, device=device
    ).unsqueeze(0).expand(batch_size, -1, -1)
    content_path = (
        query_valid
        & same_source
        & (q_kind == CONTENT_NODE)
        & (kv_kind == CONTENT_NODE)
        & (kv_logical <= q_logical)
    )
    query_path = (
        query_valid
        & same_source
        & (q_kind == QUERY_NODE)
        & (((kv_kind == CONTENT_NODE) & (kv_logical < q_logical)) | identity)
    )
    padding_self = (~query_valid) & identity
    visible = torch.cat(
        [context_visible, content_path | query_path | padding_self], dim=2
    ).unsqueeze(1)
    if backend == "sdpa":
        return visible
    if backend == "eager":
        additive = torch.zeros(visible.shape, dtype=dtype, device=device)
        additive.masked_fill_(~visible, torch.finfo(dtype).min)
        return additive
    raise ValueError(f"unsupported dense attention backend: {backend}")


def build_shared_prefix_query_batch(
    *,
    input_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    prefix_lengths: torch.Tensor,
    mask_token_id: int,
    block_size: int,
    attention_backend: str,
    model_dtype: torch.dtype,
) -> Optional[Dict[str, torch.Tensor]]:
    """Build the exact shared graph for all revealed-prefix CE terms."""

    if input_ids.ndim != 2 or hidden_states.shape[:2] != input_ids.shape:
        raise ValueError("prefix CE input/target context geometry changed")
    if anchor_positions.shape != block_keep_mask.shape:
        raise ValueError("prefix CE anchor and keep-mask shapes differ")
    if prefix_lengths.shape != block_keep_mask.shape:
        raise ValueError("prefix CE length and keep-mask shapes differ")
    if block_keep_mask.dtype != torch.bool:
        raise ValueError("prefix CE block keep mask must be boolean")
    if block_size < 2:
        raise ValueError("prefix CE requires a DFlash block")
    if bool(
        (
            block_keep_mask
            & ((prefix_lengths < 0) | (prefix_lengths > block_size - 2))
        ).any().item()
    ):
        raise ValueError("prefix CE revealed length is out of range")

    keep_cpu = block_keep_mask.detach().cpu().tolist()
    lengths_cpu = prefix_lengths.detach().cpu().tolist()
    graphs = [
        _sequence_graph(keep_row, length_row)
        for keep_row, length_row in zip(keep_cpu, lengths_cpu)
    ]
    maximum_nodes = _distributed_maximum(
        max((len(graph[0]) for graph in graphs), default=0),
        input_ids.device,
    )
    maximum_queries = _distributed_maximum(
        max((len(graph[3]) for graph in graphs), default=0),
        input_ids.device,
    )
    if maximum_queries == 0:
        return None
    if maximum_nodes <= maximum_queries:
        raise ValueError("prefix CE shared graph has no content nodes")

    batch_size, source_blocks = anchor_positions.shape
    cpu_source = torch.zeros((batch_size, maximum_nodes), dtype=torch.long)
    cpu_logical = torch.zeros_like(cpu_source)
    cpu_kind = torch.full_like(cpu_source, PADDING_NODE)
    cpu_valid = torch.zeros_like(cpu_source, dtype=torch.bool)
    cpu_queries = torch.zeros((batch_size, maximum_queries), dtype=torch.long)
    cpu_query_valid = torch.zeros_like(cpu_queries, dtype=torch.bool)
    for batch_index, (sources, logical, kinds, queries) in enumerate(graphs):
        node_count = len(sources)
        query_count = len(queries)
        if node_count:
            cpu_source[batch_index, :node_count] = torch.tensor(sources)
            cpu_logical[batch_index, :node_count] = torch.tensor(logical)
            cpu_kind[batch_index, :node_count] = torch.tensor(kinds)
            cpu_valid[batch_index, :node_count] = True
        for node_index in range(node_count, maximum_nodes):
            # Unique synthetic sources prevent padded nodes from sharing edges.
            cpu_source[batch_index, node_index] = source_blocks + node_index
        if query_count:
            cpu_queries[batch_index, :query_count] = torch.tensor(queries)
            cpu_query_valid[batch_index, :query_count] = True

    device = input_ids.device
    node_sources = cpu_source.to(device=device)
    node_logical = cpu_logical.to(device=device)
    node_kinds = cpu_kind.to(device=device)
    node_valid = cpu_valid.to(device=device)
    query_indices = cpu_queries.to(device=device)
    query_valid = cpu_query_valid.to(device=device)
    safe_sources = node_sources.clamp(max=source_blocks - 1)
    batch_indices = torch.arange(batch_size, device=device).view(-1, 1)
    selected_anchors = anchor_positions[batch_indices, safe_sources]
    node_anchors = torch.where(
        node_valid, selected_anchors, torch.zeros_like(selected_anchors)
    )
    token_positions = (selected_anchors + node_logical).clamp(
        min=0, max=input_ids.shape[1] - 1
    )
    selected_tokens = input_ids[batch_indices, token_positions]
    content = node_valid & (node_kinds == CONTENT_NODE)
    noise_ids = torch.full(
        (batch_size, maximum_nodes),
        int(mask_token_id),
        dtype=input_ids.dtype,
        device=device,
    )
    noise_ids = torch.where(content, selected_tokens, noise_ids)

    safe_query_indices = query_indices.clamp(max=maximum_nodes - 1)
    query_sources = torch.gather(safe_sources, 1, safe_query_indices)
    query_logical = torch.gather(node_logical, 1, safe_query_indices)
    query_positions = (
        anchor_positions[batch_indices, query_sources] + query_logical
    ).clamp(min=0, max=input_ids.shape[1] - 1)
    query_targets = input_ids[batch_indices, query_positions]
    query_targets = torch.where(
        query_valid, query_targets, torch.zeros_like(query_targets)
    )
    query_inputs = torch.gather(noise_ids, 1, safe_query_indices)
    if bool((query_valid & (query_inputs != mask_token_id)).any().item()):
        raise ValueError("a prefix CE query contains its own answer")
    expected_queries = int(
        (prefix_lengths * block_keep_mask.long()).sum().item()
    )
    if int(query_valid.sum().item()) != expected_queries:
        raise ValueError("prefix CE query count changed")

    context_positions = torch.arange(
        input_ids.shape[1], device=device
    ).unsqueeze(0).expand(batch_size, -1)
    node_positions = torch.where(
        node_valid,
        selected_anchors + node_logical,
        torch.zeros_like(selected_anchors),
    )
    position_ids = torch.cat([context_positions, node_positions], dim=1)
    if attention_backend == "flex_attention":
        attention_mask = _create_flex_mask(
            node_sources=node_sources,
            node_logical=node_logical,
            node_kinds=node_kinds,
            node_valid=node_valid,
            node_anchors=node_anchors,
            context_length=input_ids.shape[1],
        )
    else:
        attention_mask = _create_dense_mask(
            node_sources=node_sources,
            node_logical=node_logical,
            node_kinds=node_kinds,
            node_valid=node_valid,
            node_anchors=node_anchors,
            context_length=input_ids.shape[1],
            backend=attention_backend,
            dtype=model_dtype,
        )
    return {
        "noise_ids": noise_ids,
        "target_hidden": hidden_states,
        "position_ids": position_ids,
        "attention_mask": attention_mask,
        "query_indices": query_indices,
        "query_targets": query_targets,
        "query_valid_mask": query_valid,
        "node_sources": node_sources,
        "node_logical_positions": node_logical,
        "node_kinds": node_kinds,
        "node_valid_mask": node_valid,
    }


def compute_shared_prefix_ce(
    output_hidden: torch.Tensor,
    query_indices: torch.Tensor,
    query_targets: torch.Tensor,
    query_valid_mask: torch.Tensor,
    lm_head,
    *,
    logit_chunk_size: int,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Return the historical prefix CE sum divided by sequence batch size."""

    if output_hidden.ndim != 3:
        raise ValueError("prefix CE output hidden must have rank three")
    if (
        query_indices.ndim != 2
        or query_indices.dtype != torch.long
        or query_targets.shape != query_indices.shape
        or query_targets.dtype != torch.long
        or query_valid_mask.shape != query_indices.shape
    ):
        raise ValueError("prefix CE query tensors are invalid")
    if logit_chunk_size < 1:
        raise ValueError("prefix CE logit chunk size must be positive")
    batch_size, draft_length, hidden_size = output_hidden.shape
    safe_indices = query_indices.clamp(min=0, max=draft_length - 1)
    gathered = torch.gather(
        output_hidden,
        1,
        safe_indices.unsqueeze(-1).expand(-1, -1, hidden_size),
    )
    valid = query_valid_mask.detach().bool()
    active_hidden = gathered[valid]
    active_targets = query_targets[valid]
    if active_hidden.shape[0] == 0:
        loss_sum = output_hidden.float().sum() * 0.0
    else:
        loss_sum = output_hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, active_hidden.shape[0], logit_chunk_size):
            end = min(start + logit_chunk_size, active_hidden.shape[0])

            def ce_sum(hidden_chunk, target_chunk):
                logits = lm_head(hidden_chunk)
                return F.cross_entropy(
                    logits,
                    target_chunk,
                    reduction="sum",
                ).float()

            loss_sum = loss_sum + checkpoint(
                ce_sum,
                active_hidden[start:end],
                active_targets[start:end],
                use_reentrant=False,
            )
    denominator = loss_sum.new_tensor(float(batch_size))
    loss = loss_sum / denominator.clamp_min(1e-6)
    return loss, {
        "prefix_ce_loss_sum": loss_sum.detach(),
        "prefix_ce_denom": denominator.detach(),
        "prefix_query_count": valid.sum().detach(),
    }


__all__ = [
    "CONTENT_NODE",
    "PADDING_NODE",
    "QUERY_NODE",
    "build_shared_prefix_query_batch",
    "compute_shared_prefix_ce",
]

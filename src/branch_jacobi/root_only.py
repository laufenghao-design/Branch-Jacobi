"""Paper-faithful DFlash training operations around the official model class.

This module intentionally contains only the training pieces that are absent
from the public z-lab repository:

* random response-anchor sampling;
* clean-anchor plus MASK block construction;
* block-isolated, bidirectional DFlash attention masks;
* frozen target embedding / LM-head reuse; and
* the exponentially position-weighted DFlash cross-entropy objective.

"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dflash.model import DFlashDraftModel

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask

    FLEX_ATTENTION_AVAILABLE = True
except ImportError:
    BlockMask = None
    create_block_mask = None
    FLEX_ATTENTION_AVAILABLE = False


def create_dflash_flex_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    context_length: int,
    block_size: int,
    device: torch.device,
):
    """Create the sparse training mask described by the DFlash paper.

    Keys/values are ``[clean target context | all sampled draft blocks]`` and
    queries are the concatenated draft blocks. A query can see clean target
    positions strictly before its block anchor and every token in its own
    draft block. It cannot see another draft block.
    """

    if not FLEX_ATTENTION_AVAILABLE:
        raise RuntimeError("PyTorch Flex Attention is unavailable")

    batch_size, num_blocks = anchor_positions.shape

    def mask_mod(batch, head, query_index, kv_index):
        del head
        query_block = query_index // block_size
        safe_query_block = query_block.clamp(max=num_blocks - 1)
        anchor = anchor_positions[batch, safe_query_block]

        is_context = kv_index < context_length
        context_visible = is_context & (kv_index < anchor)

        is_draft = kv_index >= context_length
        kv_block = (kv_index - context_length) // block_size
        same_draft_block = is_draft & (query_block == kv_block)

        valid_block = block_keep_mask[batch, safe_query_block]
        in_bounds = query_block < num_blocks
        return (context_visible | same_draft_block) & valid_block & in_bounds

    query_length = num_blocks * block_size
    kv_length = context_length + query_length
    return create_block_mask(
        mask_mod,
        B=batch_size,
        H=None,
        Q_LEN=query_length,
        KV_LEN=kv_length,
        device=device,
    )


def create_dflash_dense_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    context_length: int,
    block_size: int,
    device: torch.device,
    backend: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create an equivalent dense mask for SDPA or eager attention."""

    batch_size, num_blocks = anchor_positions.shape
    query_length = num_blocks * block_size
    kv_length = context_length + query_length

    query_indices = torch.arange(query_length, device=device).view(1, 1, -1, 1)
    kv_indices = torch.arange(kv_length, device=device).view(1, 1, 1, -1)
    query_block_ids = query_indices // block_size

    expanded_anchors = anchor_positions.view(batch_size, 1, num_blocks, 1)
    expanded_anchors = expanded_anchors.repeat_interleave(block_size, dim=2)
    context_visible = (kv_indices < context_length) & (
        kv_indices < expanded_anchors
    )

    is_draft = kv_indices >= context_length
    kv_block_ids = (kv_indices - context_length) // block_size
    same_draft_block = is_draft & (query_block_ids == kv_block_ids)

    valid_blocks = block_keep_mask.view(batch_size, 1, num_blocks, 1)
    valid_blocks = valid_blocks.repeat_interleave(block_size, dim=2)
    visible = (context_visible | same_draft_block) & valid_blocks

    if backend == "sdpa":
        return visible
    if backend == "eager":
        additive_mask = torch.zeros(visible.shape, device=device, dtype=dtype)
        additive_mask.masked_fill_(~visible, torch.finfo(dtype).min)
        return additive_mask
    raise ValueError(f"Unsupported dense attention backend: {backend}")


class RootOnlyTrainingModel(nn.Module):
    """Minimal online-training wrapper for the official DFlash draft model."""

    def __init__(
        self,
        draft_model: DFlashDraftModel,
        target_lm_head: nn.Module,
        target_embed_tokens: nn.Module,
        mask_token_id: int,
        block_size: int = 16,
        attention_backend: str = "flex_attention",
        num_anchors: int = 512,
        loss_decay_gamma: float = 7.0,
        logit_chunk_size: int = 512,
    ) -> None:
        super().__init__()
        if attention_backend not in {"flex_attention", "sdpa", "eager"}:
            raise ValueError(f"Unsupported attention backend: {attention_backend}")
        if block_size < 2:
            raise ValueError("DFlash block_size must be at least 2")
        if num_anchors < 1:
            raise ValueError("num_anchors must be positive")
        if loss_decay_gamma <= 0:
            raise ValueError("loss_decay_gamma must be positive")
        if logit_chunk_size < 1:
            raise ValueError("logit_chunk_size must be positive")

        self.draft_model = draft_model
        self.lm_head = target_lm_head
        self.embed_tokens = target_embed_tokens
        self.mask_token_id = int(mask_token_id)
        self.block_size = int(block_size)
        self.attention_backend = attention_backend
        self.num_anchors = int(num_anchors)
        self.loss_decay_gamma = float(loss_decay_gamma)
        self.logit_chunk_size = int(logit_chunk_size)

        self.lm_head.requires_grad_(False)
        self.embed_tokens.requires_grad_(False)
        self.lm_head.eval()
        self.embed_tokens.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        # These modules are frozen target components and must never switch into
        # a train-time stochastic mode.
        self.lm_head.eval()
        self.embed_tokens.eval()
        return self

    def _sample_anchor_positions(
        self,
        sequence_length: int,
        loss_mask: torch.Tensor,
        device: torch.device,
        anchor_seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_anchor = max(sequence_length - self.block_size, 0)
        valid = loss_mask[:, : max_anchor + 1] > 0.5
        valid_counts = valid.sum(dim=1)

        # This follows the clean upstream SpecForge DFlash baseline. For normal
        # long sequences valid_counts is much larger than num_anchors, so the
        # requested fixed anchor count is used.
        max_num_blocks = min(
            self.num_anchors,
            max(int(valid_counts.max().item()) - 1, 0),
        )
        if max_num_blocks <= 0:
            raise ValueError(
                "No valid DFlash anchor positions; preprocessing must retain "
                "at least block_size supervised response tokens"
            )

        indices = torch.arange(max_anchor + 1, device=device)
        indices = indices.unsqueeze(0).expand(loss_mask.shape[0], -1)
        invalid_index = torch.full_like(indices, sequence_length + 1)
        masked_indices = torch.where(valid, indices, invalid_index)

        generator = None
        if anchor_seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(anchor_seed))
        random_values = torch.rand(
            loss_mask.shape[0],
            max_anchor + 1,
            device=device,
            generator=generator,
        )
        random_values = torch.where(
            valid,
            random_values,
            torch.full_like(random_values, 2.0),
        )
        sorted_indices = random_values.argsort(dim=1)
        sampled = torch.gather(masked_indices, 1, sorted_indices)
        anchors = sampled[:, :max_num_blocks].sort(dim=1).values

        block_slots = torch.arange(max_num_blocks, device=device).unsqueeze(0)
        keep_mask = block_slots < valid_counts.unsqueeze(1).clamp(
            max=max_num_blocks
        )
        anchors = torch.where(keep_mask, anchors, torch.zeros_like(anchors))
        return anchors, keep_mask

    def _create_noise_embedding(
        self,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, sequence_length = input_ids.shape
        num_blocks = anchor_positions.shape[1]
        noise_ids = torch.full(
            (batch_size, num_blocks * self.block_size),
            self.mask_token_id,
            dtype=torch.long,
            device=input_ids.device,
        )

        block_starts = torch.arange(
            num_blocks, device=input_ids.device
        ) * self.block_size
        block_starts = block_starts.unsqueeze(0).expand(batch_size, -1)
        safe_anchors = anchor_positions.clamp(0, sequence_length - 1)
        anchor_tokens = torch.gather(input_ids, 1, safe_anchors)
        anchor_tokens = torch.where(
            block_keep_mask,
            anchor_tokens,
            torch.full_like(anchor_tokens, self.mask_token_id),
        )
        batch_indices = torch.arange(
            batch_size, device=input_ids.device
        ).unsqueeze(1)
        batch_indices = batch_indices.expand(batch_size, num_blocks)
        noise_ids[batch_indices, block_starts] = anchor_tokens

        # Gradients are required with respect to draft hidden states, not with
        # respect to the frozen target embedding table.
        with torch.no_grad():
            return self.embed_tokens(noise_ids)

    def _create_attention_mask(
        self,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        context_length: int,
        dtype: torch.dtype,
    ):
        if self.attention_backend == "flex_attention":
            return create_dflash_flex_mask(
                anchor_positions,
                block_keep_mask,
                context_length,
                self.block_size,
                anchor_positions.device,
            )
        return create_dflash_dense_mask(
            anchor_positions,
            block_keep_mask,
            context_length,
            self.block_size,
            anchor_positions.device,
            self.attention_backend,
            dtype,
        )

    def _weighted_ce_and_metrics(
        self,
        output_hidden: torch.Tensor,
        target_ids: torch.Tensor,
        weight_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        flat_hidden = output_hidden.reshape(-1, output_hidden.shape[-1])
        flat_targets = target_ids.reshape(-1)
        flat_weights = weight_mask.reshape(-1)
        flat_valid = flat_weights > 0
        active_indices = flat_valid.nonzero(as_tuple=True)[0]
        if active_indices.numel() == 0:
            raise ValueError("DFlash batch has no supervised draft tokens")
        active_hidden = flat_hidden.index_select(0, active_indices)
        active_targets = flat_targets.index_select(0, active_indices)
        active_weights = flat_weights.index_select(0, active_indices)
        denominator = active_weights.sum().clamp_min(1e-6)

        # Invalid padded blocks can have fully masked attention rows. Some
        # attention kernels represent those rows as NaN. Never feed them to the
        # LM head and never derive a zero scalar from their hidden values.
        loss_sum = flat_hidden.new_zeros((), dtype=torch.float32)
        correct_count = torch.zeros(
            (), device=flat_hidden.device, dtype=torch.float32
        )
        prediction_ids = flat_targets.clone()

        for start in range(0, active_hidden.shape[0], self.logit_chunk_size):
            end = min(start + self.logit_chunk_size, active_hidden.shape[0])
            logits = self.lm_head(active_hidden[start:end])
            per_token_loss = F.cross_entropy(
                logits,
                active_targets[start:end],
                reduction="none",
            )
            loss_sum = loss_sum + (
                per_token_loss.float() * active_weights[start:end].float()
            ).sum()
            with torch.no_grad():
                predictions = logits.argmax(dim=-1)
                prediction_ids[active_indices[start:end]] = predictions
                correct_count += (
                    predictions == active_targets[start:end]
                ).sum()

        loss = loss_sum / denominator
        token_count = flat_valid.sum()
        accuracy = correct_count / token_count.clamp_min(1).float()

        with torch.no_grad():
            predictions_3d = prediction_ids.view_as(target_ids)
            valid_3d = weight_mask > 0
            token_correct = (predictions_3d == target_ids) | (~valid_3d)
            accepted_prefix = token_correct.long().cumprod(dim=2)
            accepted_prefix = accepted_prefix * valid_3d.long()
            accepted_tokens = accepted_prefix.sum(dim=2).float()
            valid_blocks = valid_3d.any(dim=2)
            accept_length_sum = (
                (accepted_tokens + 1.0) * valid_blocks.float()
            ).sum()
            valid_block_count = valid_blocks.sum()
            mean_accept_length = accept_length_sum / valid_block_count.clamp_min(
                1
            ).float()

        metrics = {
            "weighted_loss_sum": loss_sum.detach(),
            "accuracy_denom": token_count.detach(),
            "correct_count": correct_count.detach(),
            "weighted_token_denom": denominator.detach(),
            "accept_length_sum": accept_length_sum.detach(),
            "valid_block_count": valid_block_count.detach(),
            "mean_accept_length": mean_accept_length.detach(),
        }
        return loss, accuracy, metrics

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        anchor_seed: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if (
            self.attention_backend == "flex_attention"
            and not FLEX_ATTENTION_AVAILABLE
        ):
            raise RuntimeError(
                "Flex Attention is unavailable; use --attention-backend sdpa"
            )

        batch_size, sequence_length = input_ids.shape
        if hidden_states.shape[:2] != (batch_size, sequence_length):
            raise ValueError(
                "target hidden states must have shape [batch, sequence, features]"
            )
        if loss_mask.shape != input_ids.shape:
            raise ValueError("loss_mask shape must match input_ids")

        anchors, block_keep_mask = self._sample_anchor_positions(
            sequence_length,
            loss_mask,
            input_ids.device,
            anchor_seed=anchor_seed,
        )
        noise_embedding = self._create_noise_embedding(
            input_ids,
            anchors,
            block_keep_mask,
        )

        context_positions = torch.arange(
            sequence_length, device=input_ids.device
        ).unsqueeze(0)
        context_positions = context_positions.expand(batch_size, -1)
        offsets = torch.arange(
            self.block_size, device=input_ids.device
        ).view(1, 1, -1)
        draft_positions = (anchors.unsqueeze(-1) + offsets).view(batch_size, -1)
        full_position_ids = torch.cat(
            [context_positions, draft_positions],
            dim=1,
        )
        attention_mask = self._create_attention_mask(
            anchors,
            block_keep_mask,
            sequence_length,
            noise_embedding.dtype,
        )

        output_hidden = self.draft_model(
            position_ids=full_position_ids,
            attention_mask=attention_mask,
            noise_embedding=noise_embedding,
            target_hidden=hidden_states,
        )

        label_offsets = torch.arange(
            self.block_size, device=input_ids.device
        ).view(1, 1, -1)
        label_indices = anchors.unsqueeze(-1) + label_offsets
        valid_labels = label_indices < sequence_length
        safe_indices = label_indices.clamp(max=sequence_length - 1)
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchors.shape[1], -1),
            2,
            safe_indices,
        )

        weight_mask = block_keep_mask.unsqueeze(-1).expand(
            -1, -1, self.block_size
        )
        weight_mask = weight_mask.float() * valid_labels.float()
        positions_in_block = torch.arange(
            self.block_size, device=input_ids.device
        ).view(1, 1, -1)
        # Offset zero is the clean anchor and is not predicted.
        weight_mask = weight_mask * (positions_in_block > 0).float()
        original_loss_mask = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, anchors.shape[1], -1),
            2,
            safe_indices,
        )
        weight_mask = weight_mask * original_loss_mask.float()

        decay = torch.exp(
            -(positions_in_block - 1).clamp(min=0).float()
            / self.loss_decay_gamma
        )
        weight_mask = weight_mask * decay

        return self._weighted_ce_and_metrics(
            output_hidden,
            target_ids,
            weight_mask,
        )

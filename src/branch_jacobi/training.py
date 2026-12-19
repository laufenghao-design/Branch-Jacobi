"""Moving-anchor sample construction on an otherwise unchanged DFlash model.

The official DFlash anchor-position sampler, 16-slot block geometry,
bidirectional within-block attention, target feature path, and exponentially
weighted CE are preserved.  The sole baseline change is that every sampled
block reveals a uniformly balanced contiguous prefix and supervises only the
remaining MASK suffix.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from branch_jacobi.dpace_loss import compute_dpace_weights
from branch_jacobi.prefix_ce import (
    build_shared_prefix_query_batch,
    compute_shared_prefix_ce,
)
from branch_jacobi.root_only import (
    FLEX_ATTENTION_AVAILABLE,
    RootOnlyTrainingModel,
)


class MovingAnchorTrainingModel(RootOnlyTrainingModel):
    """Official DFlash training with uniformly balanced moving anchors."""

    @property
    def maximum_revealed_prefix(self) -> int:
        # Offset zero is the original clean DFlash anchor.  At least one of
        # the remaining block positions must stay masked and supervised.
        return self.block_size - 2

    def _balanced_prefix_lengths(
        self,
        block_keep_mask: torch.Tensor,
        *,
        anchor_seed: Optional[int],
    ) -> torch.Tensor:
        """Assign active blocks near-uniformly over prefix lengths 0..B-2."""

        if block_keep_mask.ndim != 2 or block_keep_mask.dtype != torch.bool:
            raise ValueError("block_keep_mask must be a rank-two bool tensor")
        choices = self.block_size - 1
        if choices < 1:
            raise ValueError("moving-anchor training requires block_size >= 2")
        flat_keep = block_keep_mask.reshape(-1)
        ordinal = flat_keep.long().cumsum(dim=0) - 1
        offset = 0 if anchor_seed is None else int(anchor_seed) % choices
        lengths = (ordinal + offset).remainder(choices)
        lengths = torch.where(flat_keep, lengths, torch.zeros_like(lengths))
        return lengths.reshape_as(block_keep_mask)

    def _moving_anchor_noise_embedding(
        self,
        input_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        prefix_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Embed ``[anchor, revealed prefix, MASK suffix]`` DFlash blocks."""

        batch_size, sequence_length = input_ids.shape
        if tuple(anchor_positions.shape) != tuple(block_keep_mask.shape):
            raise ValueError("anchor positions and block mask shapes differ")
        if tuple(prefix_lengths.shape) != tuple(block_keep_mask.shape):
            raise ValueError("prefix lengths and block mask shapes differ")
        if bool(
            (
                block_keep_mask
                & (
                    (prefix_lengths < 0)
                    | (prefix_lengths > self.maximum_revealed_prefix)
                )
            ).any().item()
        ):
            raise ValueError("moving-anchor prefix length is out of range")

        offsets = torch.arange(
            self.block_size,
            device=input_ids.device,
        ).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + offsets
        if bool((label_indices >= sequence_length).any().item()):
            raise ValueError("sampled DFlash block exceeds the sequence")
        block_tokens = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchor_positions.shape[1], -1),
            2,
            label_indices,
        )
        revealed = offsets <= prefix_lengths.unsqueeze(-1)
        revealed = revealed & block_keep_mask.unsqueeze(-1)
        noise_ids = torch.where(
            revealed,
            block_tokens,
            torch.full_like(block_tokens, self.mask_token_id),
        )
        if bool(
            (
                block_keep_mask
                & (noise_ids[:, :, 0] != block_tokens[:, :, 0])
            ).any().item()
        ):
            raise ValueError("the original DFlash anchor was not preserved")
        suffix = offsets > prefix_lengths.unsqueeze(-1)
        if bool(
            (
                suffix
                & block_keep_mask.unsqueeze(-1)
                & (noise_ids != self.mask_token_id)
            ).any().item()
        ):
            raise ValueError("a supervised suffix input contains its answer")

        with torch.no_grad():
            return self.embed_tokens(noise_ids.reshape(batch_size, -1))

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

        # This is the unmodified official DFlash anchor-position sampler.
        anchors, block_keep_mask = self._sample_anchor_positions(
            sequence_length,
            loss_mask,
            input_ids.device,
            anchor_seed=anchor_seed,
        )
        prefix_lengths = self._balanced_prefix_lengths(
            block_keep_mask,
            anchor_seed=anchor_seed,
        )
        noise_embedding = self._moving_anchor_noise_embedding(
            input_ids,
            anchors,
            block_keep_mask,
            prefix_lengths,
        )

        context_positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        ).unsqueeze(0).expand(batch_size, -1)
        offsets = torch.arange(
            self.block_size,
            device=input_ids.device,
        ).view(1, 1, -1)
        draft_positions = (anchors.unsqueeze(-1) + offsets).reshape(
            batch_size,
            -1,
        )
        full_position_ids = torch.cat(
            [context_positions, draft_positions],
            dim=1,
        )
        # Reuse the official block-isolated, bidirectional DFlash mask.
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

        label_indices = anchors.unsqueeze(-1) + offsets
        valid_labels = label_indices < sequence_length
        safe_indices = label_indices.clamp(max=sequence_length - 1)
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchors.shape[1], -1),
            2,
            safe_indices,
        )
        original_loss_mask = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, anchors.shape[1], -1),
            2,
            safe_indices,
        )

        # The fixed DFlash exponential position weighting is unchanged.  Only
        # positions after the revealed moving anchor remain supervised.
        suffix = offsets > prefix_lengths.unsqueeze(-1)
        weight_mask = (
            block_keep_mask.unsqueeze(-1)
            & valid_labels
            & suffix
            & (original_loss_mask > 0.5)
        ).float()
        decay = torch.exp(
            -(offsets - 1).clamp(min=0).float() / self.loss_decay_gamma
        )
        weight_mask = weight_mask * decay

        loss, accuracy, metrics = self._weighted_ce_and_metrics(
            output_hidden,
            target_ids,
            weight_mask,
        )
        with torch.no_grad():
            choices = self.block_size - 1
            histogram = torch.stack(
                [
                    ((prefix_lengths == value) & block_keep_mask).sum()
                    for value in range(choices)
                ]
            )
            active = block_keep_mask.sum()
            if int(active.item()) >= choices and bool((histogram == 0).any().item()):
                raise RuntimeError(
                    "moving-anchor batch failed to cover every prefix length"
                )
            metrics["moving_anchor_active_blocks"] = active.detach()
            metrics["moving_anchor_prefix_histogram"] = histogram.detach()
        return loss, accuracy, metrics


class DPACETrainingModel(MovingAnchorTrainingModel):
    """Moving-anchor samples and architecture with only the loss changed to D-PACE."""

    def __init__(self, *args, dpace_alpha: float = 0.5, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if type(dpace_alpha) is not float or not 0.0 <= dpace_alpha <= 1.0:
            raise ValueError("dpace_alpha must be a float in [0, 1]")
        self.dpace_alpha = dpace_alpha

    def _weighted_ce_and_metrics(
        self,
        output_hidden: torch.Tensor,
        target_ids: torch.Tensor,
        weight_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Apply exact prior D-PACE math to the moving-anchor supervised suffix.

        ``MovingAnchorTrainingModel`` supplies the official exponential
        weight mask. Its positive support is the desired binary suffix mask;
        the exponential values themselves are intentionally discarded because
        D-PACE is the sole loss-weighting rule in this ablation.
        """

        binary_mask = weight_mask > 0
        flat_hidden = output_hidden.reshape(-1, output_hidden.shape[-1])
        flat_targets = target_ids.reshape(-1)
        flat_valid = binary_mask.reshape(-1)
        active_indices = flat_valid.nonzero(as_tuple=True)[0]
        if active_indices.numel() == 0:
            raise ValueError("D-PACE batch has no supervised draft tokens")
        active_hidden = flat_hidden.index_select(0, active_indices)
        active_targets = flat_targets.index_select(0, active_indices)

        active_ce_chunks = []
        correct_count = torch.zeros(
            (), device=flat_hidden.device, dtype=torch.float32
        )
        prediction_ids = flat_targets.clone()
        for start in range(0, active_hidden.shape[0], self.logit_chunk_size):
            end = min(start + self.logit_chunk_size, active_hidden.shape[0])
            logits = self.lm_head(active_hidden[start:end])
            active_ce_chunks.append(
                F.cross_entropy(
                    logits,
                    active_targets[start:end],
                    reduction="none",
                ).float()
            )
            with torch.no_grad():
                predictions = logits.argmax(dim=-1)
                prediction_ids[active_indices[start:end]] = predictions
                correct_count += (
                    predictions == active_targets[start:end]
                ).sum()

        active_ce = torch.cat(active_ce_chunks, dim=0)
        flat_ce = flat_hidden.new_zeros(
            flat_targets.shape,
            dtype=torch.float32,
        ).index_copy(0, active_indices, active_ce)
        token_ce = flat_ce.view_as(target_ids)
        with torch.no_grad():
            dpace_weight = compute_dpace_weights(
                torch.exp(-token_ce),
                binary_mask,
                alpha=self.dpace_alpha,
            )
        loss_sum = (
            token_ce * dpace_weight * binary_mask.float()
        ).sum()
        # Preserve the exact previous D-PACE reduction: summed block losses
        # divided by the per-rank micro-batch size, not by the weight sum.
        denominator = loss_sum.new_tensor(float(target_ids.shape[0]))
        loss = loss_sum / denominator.clamp_min(1e-6)

        token_count = flat_valid.sum()
        accuracy = correct_count / token_count.clamp_min(1).float()
        with torch.no_grad():
            predictions_3d = prediction_ids.view_as(target_ids)
            token_correct = (predictions_3d == target_ids) | (~binary_mask)
            accepted_prefix = token_correct.long().cumprod(dim=2)
            accepted_prefix = accepted_prefix * binary_mask.long()
            accepted_tokens = accepted_prefix.sum(dim=2).float()
            valid_blocks = binary_mask.any(dim=2)
            accept_length_sum = (
                (accepted_tokens + 1.0) * valid_blocks.float()
            ).sum()
            valid_block_count = valid_blocks.sum()
            mean_accept_length = (
                accept_length_sum / valid_block_count.clamp_min(1).float()
            )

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


class BranchJacobiTrainingModel(
    DPACETrainingModel
):
    """Branch-Jacobi with D-PACE suffix weighting and causal prefix supervision."""

    def __init__(
        self,
        *args,
        prefix_ce_lambda: float = 0.2,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not 0.0 <= float(prefix_ce_lambda) <= 1.0:
            raise ValueError("prefix_ce_lambda must be in [0, 1]")
        self.prefix_ce_lambda = float(prefix_ce_lambda)

    def _forward_prefix_query(
        self,
        query_batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        expected = {
            "noise_ids",
            "target_hidden",
            "position_ids",
            "attention_mask",
            "query_indices",
            "query_targets",
            "query_valid_mask",
            "node_sources",
            "node_logical_positions",
            "node_kinds",
            "node_valid_mask",
        }
        if set(query_batch) != expected:
            raise ValueError("Branch-Jacobi prefix query batch fields changed")
        with torch.no_grad():
            noise_embedding = self.embed_tokens(query_batch["noise_ids"])
        output_hidden = self.draft_model(
            position_ids=query_batch["position_ids"],
            attention_mask=query_batch["attention_mask"],
            noise_embedding=noise_embedding,
            target_hidden=query_batch["target_hidden"],
        )
        return compute_shared_prefix_ce(
            output_hidden,
            query_batch["query_indices"],
            query_batch["query_targets"],
            query_batch["query_valid_mask"],
            self.lm_head,
            logit_chunk_size=self.logit_chunk_size,
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        anchor_seed: Optional[int] = None,
        prefix_query_batch: Optional[Dict[str, torch.Tensor]] = None,
    ):
        # A second FSDP forward evaluates the exact shared prefix-query graph
        # after the main D-PACE backward has released its activations.
        if prefix_query_batch is not None:
            if any(value is not None for value in (input_ids, hidden_states, loss_mask)):
                raise ValueError("prefix-query forward may not receive a main batch")
            return self._forward_prefix_query(prefix_query_batch)
        if input_ids is None or hidden_states is None or loss_mask is None:
            raise ValueError("Branch-Jacobi forward requires input_ids/hidden/loss_mask")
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
        prefix_lengths = self._balanced_prefix_lengths(
            block_keep_mask,
            anchor_seed=anchor_seed,
        )
        noise_embedding = self._moving_anchor_noise_embedding(
            input_ids,
            anchors,
            block_keep_mask,
            prefix_lengths,
        )
        context_positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        ).unsqueeze(0).expand(batch_size, -1)
        offsets = torch.arange(
            self.block_size,
            device=input_ids.device,
        ).view(1, 1, -1)
        draft_positions = (anchors.unsqueeze(-1) + offsets).reshape(
            batch_size,
            -1,
        )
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

        label_indices = anchors.unsqueeze(-1) + offsets
        valid_labels = label_indices < sequence_length
        safe_indices = label_indices.clamp(max=sequence_length - 1)
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, anchors.shape[1], -1),
            2,
            safe_indices,
        )
        original_loss_mask = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, anchors.shape[1], -1),
            2,
            safe_indices,
        )
        suffix = offsets > prefix_lengths.unsqueeze(-1)
        binary_mask = (
            block_keep_mask.unsqueeze(-1)
            & valid_labels
            & suffix
            & (original_loss_mask > 0.5)
        ).float()
        # Positive magnitudes are irrelevant to the Branch-Jacobi implementation; the
        # call retains the same parent interface and D-PACE uses only support.
        loss, accuracy, metrics = self._weighted_ce_and_metrics(
            output_hidden,
            target_ids,
            binary_mask,
        )
        with torch.no_grad():
            choices = self.block_size - 1
            histogram = torch.stack(
                [
                    ((prefix_lengths == value) & block_keep_mask).sum()
                    for value in range(choices)
                ]
            )
            active = block_keep_mask.sum()
            if int(active.item()) >= choices and bool((histogram == 0).any().item()):
                raise RuntimeError(
                    "moving-anchor batch failed to cover every prefix length"
                )
            metrics["moving_anchor_active_blocks"] = active.detach()
            metrics["moving_anchor_prefix_histogram"] = histogram.detach()

        query_batch = build_shared_prefix_query_batch(
            input_ids=input_ids,
            hidden_states=hidden_states,
            anchor_positions=anchors,
            block_keep_mask=block_keep_mask,
            prefix_lengths=prefix_lengths,
            mask_token_id=self.mask_token_id,
            block_size=self.block_size,
            attention_backend=self.attention_backend,
            model_dtype=noise_embedding.dtype,
        )
        if query_batch is None:
            raise RuntimeError("balanced moving-anchor batch unexpectedly has no prefix queries")
        return loss, accuracy, metrics, query_batch


__all__ = [
    "BranchJacobiTrainingModel",
    "DPACETrainingModel",
    "MovingAnchorTrainingModel",
]

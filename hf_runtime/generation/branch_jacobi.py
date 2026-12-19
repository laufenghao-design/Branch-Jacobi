# Modified for Branch-Jacobi; see NOTICE.md and licenses/D2SD-APACHE-2.0.txt.
"""Branch-Jacobi generation with a draft-pass budget F from 1 to 5."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

import torch
from transformers import DynamicCache

from model import CascadeGraphRunner, DFlashDraftModel, extract_context_feature
from .selector_reference import PrefixSelection, _build_branch_rows, _select_prefix_commit
from .timing import common_n_tpot
from .packed_refinement import (
    FirstRefinementInputs,
    FirstRefinementSelection,
    SubsequentRefinementInputs,
    SubsequentRefinementSelection,
)


def _sync_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def _new_cache(model) -> DynamicCache:
    try:
        return DynamicCache(config=model.config)
    except TypeError:
        return DynamicCache()


def _greedy(logits: torch.Tensor) -> torch.Tensor:
    return torch.argmax(logits, dim=-1)


def _sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Sample target tokens; temperature zero remains bit-identical greedy."""
    if temperature < 1e-5:
        return _greedy(logits)
    shape = logits.shape[:-1]
    probabilities = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(
        probabilities.reshape(-1, probabilities.shape[-1]), num_samples=1
    ).view(shape)


@dataclass
class GenerationResult:
    output_ids: torch.Tensor
    num_input_tokens: int
    num_output_tokens: int
    time_to_first_token: float
    decode_seconds: float
    paper_tpot_seconds: float
    acceptance_lengths: list[int]

    @property
    def aal(self) -> float:
        if not self.acceptance_lengths:
            return 1.0
        return sum(self.acceptance_lengths) / len(self.acceptance_lengths)


class BranchJacobiGenerator:
    def __init__(
        self,
        target,
        draft: DFlashDraftModel,
        passes: int,
        cascade_runner: CascadeGraphRunner | None = None,
    ) -> None:
        if passes not in range(1, 6):
            raise ValueError("The draft-pass budget F must be between 1 and 5")
        self.target = target
        self.draft = draft
        self.passes = passes
        self.block_size = int(draft.block_size)
        self.cascade_runner = cascade_runner
        if passes >= 2 and cascade_runner is None:
            raise ValueError("Packed refinement requires a cascade runner")
        self._first_inputs: FirstRefinementInputs | None = None
        self._first_selection: FirstRefinementSelection | None = None
        self._subsequent_inputs: SubsequentRefinementInputs | None = None
        self._subsequent_selection: SubsequentRefinementSelection | None = None
        if passes >= 2:
            embedding = self.target.model.embed_tokens
            device = next(draft.parameters()).device
            dtype = next(draft.parameters()).dtype
            self._first_inputs = FirstRefinementInputs(
                embedding=embedding,
                block_size=self.block_size,
                mask_token=int(draft.mask_token_id),
            )
            self._first_selection = FirstRefinementSelection(
                lm_head=self.target.lm_head,
                block_size=self.block_size,
                hidden_size=int(draft.config.hidden_size),
                hidden_dtype=dtype,
                device=device,
            )
            if passes >= 3:
                self._subsequent_inputs = SubsequentRefinementInputs(
                    embedding=embedding,
                    block_size=self.block_size,
                    mask_token=int(draft.mask_token_id),
                )
                self._subsequent_selection = SubsequentRefinementSelection(
                    lm_head=self.target.lm_head,
                    block_size=self.block_size,
                    hidden_size=int(draft.config.hidden_size),
                    hidden_dtype=dtype,
                    device=device,
                )

    def _draft_first(
        self,
        root: torch.Tensor,
        target_hidden: torch.Tensor,
        cache: DynamicCache,
        start: int,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        mask = int(self.draft.mask_token_id)
        ids = torch.full(
            (1, self.block_size), mask, dtype=torch.long, device=root.device
        )
        ids[:, 0] = root
        noise = self.target.model.embed_tokens(ids)
        past_len = int(cache.get_seq_length())
        position_ids = torch.cat(
            (
                positions[:, past_len:start],
                positions[:, start : start + self.block_size],
            ),
            dim=1,
        )
        hidden = self.draft(
            target_hidden=target_hidden,
            noise_embedding=noise,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            is_causal=False,
        )
        logits = self.target.lm_head(hidden[:, 1:, :])
        proposal = _greedy(logits)[0]
        cache.crop(start)
        return proposal

    def _draft_second(
        self,
        root: torch.Tensor,
        proposal: torch.Tensor,
        cache: DynamicCache,
        start: int,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        assert self._first_inputs is not None
        assert self._first_selection is not None
        noise = self._first_inputs.run(root, proposal)
        assert self.cascade_runner is not None
        hidden = self.draft.forward_second_draft_fast(
            noise_embedding=noise,
            position_ids=positions[:, start : start + self.block_size],
            past_key_values=cache,
            cascade_graph_runner=self.cascade_runner,
        )
        return self._first_selection.run(hidden, proposal)

    def _draft_second_with_certified(
        self,
        root: torch.Tensor,
        proposal: torch.Tensor,
        cache: DynamicCache,
        start: int,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._first_inputs is not None
        assert self._first_selection is not None
        noise = self._first_inputs.run(root, proposal)
        assert self.cascade_runner is not None
        hidden = self.draft.forward_second_draft_fast(
            noise_embedding=noise,
            position_ids=positions[:, start : start + self.block_size],
            past_key_values=cache,
            cascade_graph_runner=self.cascade_runner,
        )
        return self._first_selection.run_with_certified(hidden, proposal)

    def _draft_refine(
        self,
        root: torch.Tensor,
        proposal: torch.Tensor,
        certified_count: torch.Tensor,
        cache: DynamicCache,
        start: int,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._subsequent_inputs is not None
        assert self._subsequent_selection is not None
        noise = self._subsequent_inputs.run(root, proposal, certified_count)
        assert self.cascade_runner is not None
        hidden = self.draft.forward_second_draft_fast(
            noise_embedding=noise,
            position_ids=positions[:, start : start + self.block_size],
            past_key_values=cache,
            cascade_graph_runner=self.cascade_runner,
        )
        return self._subsequent_selection.run(hidden, proposal, certified_count)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        stop_token_ids: Iterable[int] = (),
        temperature: float = 0.0,
    ) -> GenerationResult:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("D2SD-style benchmark is single-sequence only")
        target = self.target
        draft = self.draft
        device = next(target.parameters()).device
        input_ids = input_ids.to(device)
        input_len = int(input_ids.shape[1])
        max_length = input_len + int(max_new_tokens)
        output_ids = torch.full(
            (1, max_length + self.block_size + 1),
            int(draft.mask_token_id),
            dtype=torch.long,
            device=device,
        )
        output_ids[:, :input_len] = input_ids
        positions = torch.arange(output_ids.shape[1], device=device).unsqueeze(0)
        target_cache = _new_cache(target)
        draft_cache = DynamicCache()

        prefill_start = _sync_time()
        output = target(
            input_ids,
            position_ids=positions[:, :input_len],
            past_key_values=target_cache,
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=True,
        )
        root = _sample(output.logits, temperature)[:, -1]
        output_ids[:, input_len] = root
        target_hidden = extract_context_feature(
            output.hidden_states, draft.target_layer_ids
        )
        ttft = _sync_time() - prefill_start

        start = input_len
        stop = {int(x) for x in stop_token_ids}
        acceptance_lengths: list[int] = []
        decode_start: float | None = None
        while start < max_length and int(output_ids[0, start].item()) not in stop:
            proposal = self._draft_first(
                output_ids[:, start], target_hidden, draft_cache, start, positions
            )

            # Exclude only the first cache-priming proposal. Time every refinement.
            if decode_start is None:
                decode_start = _sync_time()

            if self.passes == 2:
                proposal = self._draft_second(
                    output_ids[:, start],
                    proposal,
                    draft_cache,
                    start,
                    positions,
                )
            elif self.passes >= 3:
                proposal, certified_count = self._draft_second_with_certified(
                    output_ids[:, start],
                    proposal,
                    draft_cache,
                    start,
                    positions,
                )
                proposal, certified_count = self._draft_refine(
                    output_ids[:, start],
                    proposal,
                    certified_count,
                    draft_cache,
                    start,
                    positions,
                )
                if self.passes >= 4:
                    proposal, certified_count = self._draft_refine(
                        output_ids[:, start],
                        proposal,
                        certified_count,
                        draft_cache,
                        start,
                        positions,
                    )
                if self.passes == 5:
                    proposal, certified_count = self._draft_refine(
                        output_ids[:, start],
                        proposal,
                        certified_count,
                        draft_cache,
                        start,
                        positions,
                    )

            verify_ids = torch.cat((output_ids[:, start : start + 1], proposal[None]), dim=1)
            verify_output = target(
                verify_ids,
                position_ids=positions[:, start : start + self.block_size],
                past_key_values=target_cache,
                use_cache=True,
                output_hidden_states=True,
            )
            # Refinement returns the same deterministic complete-branch
            # proposals used at temperature zero. Sampling the target posterior
            # and accepting its common prefix is exact delta-q speculative
            # sampling: accept probability is p(proposal), and the first
            # mismatch is distributed as p conditioned on not-proposal.
            posterior = _sample(verify_output.logits, temperature)
            accepted = int(
                (proposal[None] == posterior[:, :-1])
                .to(torch.int64)
                .cumprod(dim=1)
                .sum()
                .item()
            )
            advance = accepted + 1
            output_ids[:, start : start + advance] = verify_ids[:, :advance]
            output_ids[:, start + advance] = posterior[:, accepted]
            start += advance
            target_cache.crop(start)
            target_hidden = extract_context_feature(
                verify_output.hidden_states, draft.target_layer_ids
            )[:, :advance, :]
            acceptance_lengths.append(advance)

            visible_end = min(start + 1, max_length)
            if stop and any(
                int(token) in stop
                for token in output_ids[0, input_len:visible_end].tolist()
            ):
                break

        decode_end = _sync_time()
        if decode_start is None:
            decode_start = decode_end
        end = min(start + 1, max_length)
        result_ids = output_ids[:, :end]
        if stop:
            for index, token in enumerate(result_ids[0, input_len:].tolist()):
                if int(token) in stop:
                    result_ids = result_ids[:, : input_len + index + 1]
                    break
        output_count = int(result_ids.shape[1]) - input_len
        decode_seconds = decode_end - decode_start
        return GenerationResult(
            output_ids=result_ids,
            num_input_tokens=input_len,
            num_output_tokens=output_count,
            time_to_first_token=ttft,
            decode_seconds=decode_seconds,
            paper_tpot_seconds=decode_seconds / max(output_count, 1),
            acceptance_lengths=acceptance_lengths,
        )


@torch.inference_mode()
def baseline_tpot(
    target,
    input_ids: torch.Tensor,
    num_tokens: int,
    temperature: float = 0.0,
) -> float:
    """Time N-1 decode steps after prefill/first token; report elapsed / N."""
    device = next(target.parameters()).device
    input_ids = input_ids.to(device)
    cache = _new_cache(target)
    output = target(
        input_ids,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    next_token = _sample(output.logits, temperature)[:, -1:]
    begin = _sync_time()
    for _ in range(max(num_tokens - 1, 0)):
        output = target(
            next_token,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        next_token = _sample(output.logits, temperature)[:, -1:]
    elapsed = _sync_time() - begin
    return common_n_tpot(elapsed, num_tokens)

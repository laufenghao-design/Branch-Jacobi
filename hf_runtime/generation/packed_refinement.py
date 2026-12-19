# Modified for Branch-Jacobi; see NOTICE.md and licenses/D2SD-APACHE-2.0.txt.
"""Packed branches for first-MASK certification and complete-branch selection.

The first refinement uses B-2 rows. Subsequent refinements use B-3 rows
and track the certified prefix on the GPU. The initial proposal, target
verification and target-only timing are handled by the generator.
"""
from __future__ import annotations

import torch


class FirstRefinementInputs:
    """Build the first refinement rows and their embeddings without host round trips."""

    def __init__(self, embedding: torch.nn.Embedding, block_size: int, mask_token: int):
        self.embedding = embedding
        self.block_size = int(block_size)
        self.proposal_width = self.block_size - 1
        self.row_count = self.proposal_width - 1
        if self.row_count <= 0:
            raise ValueError("Refinement requires block_size >= 3")

        device = embedding.weight.device
        self.root = torch.zeros((1,), dtype=torch.long, device=device)
        self.proposal = torch.zeros(
            (self.proposal_width,), dtype=torch.long, device=device
        )
        self.starts = torch.arange(1, self.proposal_width, device=device)
        positions = torch.arange(self.proposal_width, device=device).unsqueeze(0)
        self.anchored = positions < self.starts.unsqueeze(1)
        self.mask_fill = torch.full(
            (self.row_count, self.proposal_width),
            int(mask_token),
            dtype=torch.long,
            device=device,
        )
        self.ids = torch.full(
            (self.row_count, self.block_size),
            int(mask_token),
            dtype=torch.long,
            device=device,
        )
        self.noise = torch.empty(
            (self.row_count, self.block_size, embedding.weight.shape[1]),
            dtype=embedding.weight.dtype,
            device=device,
        )
        self._graph: torch.cuda.CUDAGraph | None = None
        self._capture()

    def _execute(self) -> None:
        self.ids[:, 0].copy_(self.root.expand(self.row_count))
        torch.where(
            self.anchored,
            self.proposal.unsqueeze(0),
            self.mask_fill,
            out=self.ids[:, 1:],
        )
        torch.index_select(
            self.embedding.weight,
            0,
            self.ids.reshape(-1),
            out=self.noise.reshape(-1, self.noise.shape[-1]),
        )

    def _capture(self) -> None:
        current = torch.cuda.current_stream()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(current)
        with torch.inference_mode(), torch.cuda.stream(capture_stream):
            for _ in range(3):
                self._execute()
        current.wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, stream=capture_stream):
            self._execute()
        current.wait_stream(capture_stream)
        self._graph = graph

    def run(self, root: torch.Tensor, proposal: torch.Tensor) -> torch.Tensor:
        self.root.copy_(root.reshape(1))
        self.proposal.copy_(proposal)
        assert self._graph is not None
        self._graph.replay()
        return self.noise


class FirstRefinementSelection:
    """Project only live suffix states and select the first refinement result on the GPU."""

    def __init__(
        self,
        lm_head: torch.nn.Module,
        block_size: int,
        hidden_size: int,
        hidden_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.lm_head = lm_head
        self.block_size = int(block_size)
        self.proposal_width = self.block_size - 1
        self.row_count = self.proposal_width - 1
        self.hidden = torch.empty(
            (self.row_count, self.block_size, int(hidden_size)),
            dtype=hidden_dtype,
            device=device,
        )
        self.proposal = torch.zeros(
            (self.proposal_width,), dtype=torch.long, device=device
        )
        starts = torch.arange(1, self.proposal_width, device=device)
        positions = torch.arange(self.proposal_width, device=device).unsqueeze(0)
        self.suffix_mask = positions >= starts.unsqueeze(1)
        self.suffix_row, self.suffix_position = self.suffix_mask.nonzero(
            as_tuple=True
        )
        self.suffix_flat = (
            self.suffix_row * self.proposal_width + self.suffix_position
        )
        expected_live = self.row_count * (self.row_count + 1) // 2
        if int(self.suffix_row.numel()) != expected_live:
            raise RuntimeError("invalid refinement triangular suffix layout")
        self.candidates = torch.empty(
            (self.row_count, self.proposal_width),
            dtype=torch.long,
            device=device,
        )
        self.output = torch.empty_like(self.proposal)
        self.certified_after = torch.empty((), dtype=torch.long, device=device)
        row = torch.arange(self.row_count, device=device).unsqueeze(1)
        pos = torch.arange(self.proposal_width, device=device).unsqueeze(0)
        self.first_bad_width = torch.maximum(row + 1, pos)
        self.valid_compare = pos >= 1
        self.sentinel = torch.full_like(
            self.first_bad_width, self.row_count + 1
        )
        self._graph: torch.cuda.CUDAGraph | None = None
        self._capture()

    @property
    def live_lm_head_tokens(self) -> int:
        return int(self.suffix_row.numel())

    def _execute(self) -> None:
        # hidden[:, 1:] maps exactly to the P proposal positions.  Positions
        # before each row's moving anchor are frozen and never affect selection,
        # so projecting them through the vocabulary head is redundant.
        proposal_hidden = self.hidden[:, 1:, :].reshape(
            self.row_count * self.proposal_width, self.hidden.shape[-1]
        )
        suffix_hidden = torch.index_select(
            proposal_hidden, 0, self.suffix_flat
        )
        suffix_ids = torch.argmax(self.lm_head(suffix_hidden), dim=-1)

        self.candidates.copy_(self.proposal.unsqueeze(0).expand_as(self.candidates))
        self.candidates[self.suffix_row, self.suffix_position] = suffix_ids

        output, certified_after = select_first_mask_complete_branch(
            self.candidates, self.proposal, 1
        )
        self.output.copy_(output)
        self.certified_after.copy_(certified_after)

    def _capture(self) -> None:
        current = torch.cuda.current_stream()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(current)
        with torch.inference_mode(), torch.cuda.stream(capture_stream):
            for _ in range(3):
                self._execute()
        current.wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, stream=capture_stream):
            self._execute()
        current.wait_stream(capture_stream)
        self._graph = graph

    def run(self, hidden: torch.Tensor, proposal: torch.Tensor) -> torch.Tensor:
        self.hidden.copy_(hidden)
        self.proposal.copy_(proposal)
        assert self._graph is not None
        self._graph.replay()
        return self.output

    def run_with_certified(
        self, hidden: torch.Tensor, proposal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.hidden.copy_(hidden)
        self.proposal.copy_(proposal)
        assert self._graph is not None
        self._graph.replay()
        return self.output, self.certified_after


def select_first_mask_complete_branch(candidates, proposal, certified_count):
    """Keep full branches; certify consecutive old-prefix first-MASK matches.

    At the first mismatch j, choose the branch anchored at j-1 (one-based),
    which predicts the correct token j. Its complete suffix remains provisional.
    No extra draft forwards, branch shapes, sampling, or timers are changed.
    """
    row_count, proposal_width = candidates.shape
    if isinstance(certified_count, int):
        certified_count = torch.full((), certified_count, dtype=torch.long, device=candidates.device)
    rows = torch.arange(row_count, device=candidates.device)
    active_count = proposal_width - certified_count
    positions = rows + certified_count
    safe_positions = torch.clamp(positions, max=proposal_width - 1)
    first_masks = candidates.gather(1, safe_positions[:, None]).squeeze(1)
    mismatch = (rows < active_count) & (first_masks != proposal[safe_positions])
    first_bad = torch.where(mismatch, positions, proposal_width).amin()
    last_active = torch.clamp(active_count - 1, min=0)
    selected_row = torch.minimum(torch.clamp(first_bad - certified_count, min=0), last_active).reshape(1)
    selected = torch.index_select(candidates, 0, selected_row)[0]
    output = torch.where(active_count > 0, selected, proposal)
    certified_after = torch.minimum(first_bad + 1, torch.full_like(first_bad, proposal_width))
    return output, certified_after


def select_prefix_commit_dynamic(candidates, proposal, certified_count):
    return select_first_mask_complete_branch(candidates, proposal, certified_count)


class SubsequentRefinementInputs:
    """Build all possible third-pass rows with a GPU-resident anchor length."""

    def __init__(self, embedding: torch.nn.Embedding, block_size: int, mask_token: int):
        self.embedding = embedding
        self.block_size = int(block_size)
        self.proposal_width = self.block_size - 1
        # After the first refinement at least two proposal positions are certified.
        self.row_count = self.proposal_width - 2
        if self.row_count <= 0:
            raise ValueError("Subsequent refinement requires block_size >= 4")

        device = embedding.weight.device
        self.root = torch.zeros((1,), dtype=torch.long, device=device)
        self.proposal = torch.zeros(
            (self.proposal_width,), dtype=torch.long, device=device
        )
        self.certified = torch.full((), 2, dtype=torch.long, device=device)
        self.row_offsets = torch.arange(self.row_count, device=device)
        self.max_start = torch.full(
            (), self.proposal_width - 1, dtype=torch.long, device=device
        )
        self.starts = torch.empty(
            (self.row_count,), dtype=torch.long, device=device
        )
        self.positions = torch.arange(
            self.proposal_width, device=device
        ).unsqueeze(0)
        self.mask_fill = torch.full(
            (self.row_count, self.proposal_width),
            int(mask_token),
            dtype=torch.long,
            device=device,
        )
        self.ids = torch.full(
            (self.row_count, self.block_size),
            int(mask_token),
            dtype=torch.long,
            device=device,
        )
        self.noise = torch.empty(
            (self.row_count, self.block_size, embedding.weight.shape[1]),
            dtype=embedding.weight.dtype,
            device=device,
        )
        self._graph: torch.cuda.CUDAGraph | None = None
        self._capture()

    def _execute(self) -> None:
        torch.minimum(
            self.certified + self.row_offsets, self.max_start, out=self.starts
        )
        self.ids[:, 0].copy_(self.root.expand(self.row_count))
        anchored = self.positions < self.starts.unsqueeze(1)
        torch.where(
            anchored,
            self.proposal.unsqueeze(0),
            self.mask_fill,
            out=self.ids[:, 1:],
        )
        torch.index_select(
            self.embedding.weight,
            0,
            self.ids.reshape(-1),
            out=self.noise.reshape(-1, self.noise.shape[-1]),
        )

    def _capture(self) -> None:
        current = torch.cuda.current_stream()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(current)
        with torch.inference_mode(), torch.cuda.stream(capture_stream):
            for _ in range(3):
                self._execute()
        current.wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, stream=capture_stream):
            self._execute()
        current.wait_stream(capture_stream)
        self._graph = graph

    def run(
        self,
        root: torch.Tensor,
        proposal: torch.Tensor,
        certified_count: torch.Tensor,
    ) -> torch.Tensor:
        self.root.copy_(root.reshape(1))
        self.proposal.copy_(proposal)
        self.certified.copy_(certified_count)
        assert self._graph is not None
        self._graph.replay()
        return self.noise


class SubsequentRefinementSelection:
    """Project the live suffix triangle for later refinements and select entirely on the GPU."""

    def __init__(
        self,
        lm_head: torch.nn.Module,
        block_size: int,
        hidden_size: int,
        hidden_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.lm_head = lm_head
        self.block_size = int(block_size)
        self.proposal_width = self.block_size - 1
        self.row_count = self.proposal_width - 2
        self.hidden = torch.empty(
            (self.row_count, self.block_size, int(hidden_size)),
            dtype=hidden_dtype,
            device=device,
        )
        self.proposal = torch.zeros(
            (self.proposal_width,), dtype=torch.long, device=device
        )
        self.certified = torch.full((), 2, dtype=torch.long, device=device)
        self.output = torch.empty_like(self.proposal)
        self.certified_after = torch.empty((), dtype=torch.long, device=device)

        slot_rows = []
        slot_offsets = []
        slot_bases = []
        cursor = 0
        for row in range(self.row_count):
            slot_bases.append(cursor)
            capacity = self.proposal_width - (2 + row)
            for offset in range(capacity):
                slot_rows.append(row)
                slot_offsets.append(offset)
            cursor += capacity
        self.slot_rows = torch.tensor(slot_rows, dtype=torch.long, device=device)
        self.slot_offsets = torch.tensor(
            slot_offsets, dtype=torch.long, device=device
        )
        self.slot_bases = torch.tensor(
            slot_bases, dtype=torch.long, device=device
        ).unsqueeze(1)
        self.row_grid = torch.arange(
            self.row_count, device=device
        ).unsqueeze(1)
        self.position_grid = torch.arange(
            self.proposal_width, device=device
        ).unsqueeze(0)
        self.capacity = (
            self.proposal_width - (2 + self.row_grid)
        )
        self.max_position = torch.full(
            (), self.proposal_width - 1, dtype=torch.long, device=device
        )
        self._graph: torch.cuda.CUDAGraph | None = None
        self._capture()

    @property
    def live_lm_head_tokens(self) -> int:
        return int(self.slot_rows.numel())

    def _execute(self) -> None:
        proposal_hidden = self.hidden[:, 1:, :].reshape(
            self.row_count * self.proposal_width, self.hidden.shape[-1]
        )
        gather_positions = torch.minimum(
            self.certified + self.slot_rows + self.slot_offsets,
            self.max_position,
        )
        gather_flat = self.slot_rows * self.proposal_width + gather_positions
        suffix_hidden = torch.index_select(proposal_hidden, 0, gather_flat)
        suffix_ids = torch.argmax(self.lm_head(suffix_hidden), dim=-1)

        starts = torch.minimum(
            self.certified + self.row_grid, self.max_position
        )
        active_count = self.proposal_width - self.certified
        valid_suffix = (
            (self.row_grid < active_count)
            & (self.position_grid >= starts)
        )
        offsets = torch.clamp(
            self.position_grid - starts,
            min=0,
        )
        offsets = torch.minimum(offsets, self.capacity - 1)
        slot_lookup = self.slot_bases + offsets
        predicted = torch.index_select(
            suffix_ids, 0, slot_lookup.reshape(-1)
        ).reshape(self.row_count, self.proposal_width)
        candidates = torch.where(
            valid_suffix, predicted, self.proposal.unsqueeze(0)
        )
        output, certified_after = select_prefix_commit_dynamic(
            candidates, self.proposal, self.certified
        )
        self.output.copy_(output)
        self.certified_after.copy_(certified_after)

    def _capture(self) -> None:
        current = torch.cuda.current_stream()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(current)
        with torch.inference_mode(), torch.cuda.stream(capture_stream):
            for _ in range(3):
                self._execute()
        current.wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, stream=capture_stream):
            self._execute()
        current.wait_stream(capture_stream)
        self._graph = graph

    def run(
        self,
        hidden: torch.Tensor,
        proposal: torch.Tensor,
        certified_count: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.hidden.copy_(hidden)
        self.proposal.copy_(proposal)
        self.certified.copy_(certified_count)
        assert self._graph is not None
        self._graph.replay()
        return self.output, self.certified_after

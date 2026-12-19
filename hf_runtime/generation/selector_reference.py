"""Dependency-free first-MASK selector used for CPU correctness checks.

This reference is extracted without algorithm changes from the evaluated
first-MASK generator. GPU generation uses the tensor implementation in
``packed_refinement.py``. A complete branch is returned; later suffix tokens remain
provisional. Anchors are zero-based prefix lengths.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

@dataclass(frozen=True)
class PrefixSelection:
    proposal: tuple[int, ...]
    certified_after: int
    selected_start: int


def _build_branch_rows(
    root: int,
    proposal: Sequence[int],
    certified_count: int,
    mask_token: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    starts = tuple(range(certified_count, len(proposal)))
    rows = tuple(
        (root,) + tuple(proposal[:start]) + (mask_token,) * (len(proposal) - start)
        for start in starts
    )
    return rows, starts


def _select_prefix_commit(
    proposal: Sequence[int],
    certified_count: int,
    starts: Sequence[int],
    suffixes: Sequence[Sequence[int]],
) -> PrefixSelection:
    frozen = tuple(int(x) for x in proposal)
    candidates = tuple(
        frozen[:start] + tuple(int(x) for x in suffix)
        for start, suffix in zip(starts, suffixes)
    )
    if certified_count >= len(frozen):
        return PrefixSelection(frozen, len(frozen), len(frozen) - 1)
    for row, position in enumerate(range(certified_count, len(frozen))):
        if candidates[row][position] != frozen[position]:
            return PrefixSelection(candidates[row], position + 1, position)
    return PrefixSelection(candidates[-1], len(frozen), len(frozen) - 1)



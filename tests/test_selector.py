"""CPU-only first-MASK checks; optional tensor checks use an existing PyTorch.

Run: python -m unittest discover -s tests -p 'test_selector*.py' -v
No model weights, CUDA, network access, or dependency installation is needed.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import itertools
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hf_runtime"))
from generation.selector_reference import _build_branch_rows, _select_prefix_commit


def select(proposal, certified, candidates):
    starts = tuple(range(certified, len(proposal)))
    return _select_prefix_commit(proposal, certified, starts,
                                 [row[start:] for row, start in zip(candidates, starts)])


def lcp(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), len(left))


class SelectorSemanticsTests(unittest.TestCase):
    def test_new_rule_differs_from_interval_agreement(self):
        proposal = (10, 20, 90, 99)
        branches = ((10, 20, 30, 40), (10, 20, 50, 60), (10, 20, 90, 70))
        result = select(proposal, 1, branches)
        # v2=20 matches; v3=50 differs. Return C2, regardless of C1's provisional 30.
        self.assertEqual(result.proposal, branches[1])
        self.assertEqual((result.certified_after, result.selected_start), (3, 2))
        self.assertNotEqual(result.proposal, branches[0])  # Old interval rule selected C1.

    def test_first_mismatch_preserves_complete_provisional_suffix(self):
        result = select((1, 1, 1), 1, ((1, 2, 3), (1, 1, 4)))
        self.assertEqual(result.proposal, (1, 2, 3))
        self.assertEqual(result.certified_after, 2)
        # Even if the AR path happens to be (1,2,3), the pass only certifies two.

    def test_all_match_selects_last_complete_branch(self):
        result = select((1, 2, 3, 4), 1,
                        ((1, 2, 90, 91), (1, 2, 3, 92), (1, 2, 3, 4)))
        self.assertEqual(result.proposal, (1, 2, 3, 4))
        self.assertEqual((result.certified_after, result.selected_start), (4, 3))

    def test_last_live_anchor_and_full_certification(self):
        self.assertEqual(select((1, 2, 3, 4), 3, ((1, 2, 3, 8),)).certified_after, 4)
        done = select((1, 2, 3, 4), 4, ())
        self.assertEqual((done.proposal, done.certified_after), ((1, 2, 3, 4), 4))
        self.assertEqual(select((7,), 1, ()).proposal, (7,))

    def test_branch_rows_keep_the_complete_mask_suffix(self):
        rows, starts = _build_branch_rows(100, (1, 2, 3, 4), 2, -1)
        self.assertEqual(starts, (2, 3))
        self.assertEqual(rows, ((100, 1, 2, -1, -1), (100, 1, 2, 3, -1)))

    def test_soundness_against_independent_recursive_oracles(self):
        rng = random.Random(19)
        # A tabulated prefix->token recurrence defines D independently of the selector.
        for width in range(1, 8):
            for _ in range(30):
                oracle = {prefix: rng.randrange(3) for n in range(width)
                          for prefix in itertools.product(range(3), repeat=n)}
                path = ()
                for _ in range(width):
                    path += (oracle[path],)
                proposal = (path[0],) + tuple(rng.randrange(3) for _ in range(width - 1))
                certified = 1
                while certified < width:
                    old_lcp = lcp(proposal, path)
                    candidates = []
                    for start in range(certified, width):
                        candidates.append(proposal[:start] + (oracle[proposal[:start]],) +
                                          tuple(rng.randrange(3) for _ in range(width - start - 1)))
                    result = select(proposal, certified, candidates)
                    self.assertEqual(result.certified_after, min(old_lcp + 1, width))
                    self.assertEqual(result.proposal[:result.certified_after], path[:result.certified_after])
                    self.assertIn(result.proposal, candidates)
                    self.assertGreater(result.certified_after, certified)
                    proposal, certified = result.proposal, result.certified_after
                self.assertEqual(proposal, path)


class RuntimeWiringTests(unittest.TestCase):
    def test_refinement_matches_evaluated_tensor_operations(self):
        # Snapshot of the renamed kernel, checked against the original operations.
        path = ROOT / "hf_runtime/generation/packed_refinement.py"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(actual, "35a9698e8a8cf11defced66329df14d6f3e1060a674e1661350e4af03d1c2acc")

    def test_both_tails_call_the_firstmask_selector(self):
        tree = ast.parse((ROOT / "hf_runtime/generation/packed_refinement.py").read_text())
        named = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        for cls, function in (("FirstRefinementSelection", "select_first_mask_complete_branch"),
                              ("SubsequentRefinementSelection", "select_prefix_commit_dynamic")):
            calls = {node.func.id for node in ast.walk(named[cls])
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
            self.assertIn(function, calls)
        wrapper = named["select_prefix_commit_dynamic"]
        self.assertEqual(wrapper.body[0].value.func.id, "select_first_mask_complete_branch")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no dependency installation requested")
class TensorSelectorTests(unittest.TestCase):
    def test_tensor_selector_matches_reference_including_padded_rows(self):
        import torch
        from generation.packed_refinement import select_first_mask_complete_branch
        rng = random.Random(23)
        for width in range(2, 17):
            for certified in range(1, width + 1):
                for _ in range(8):
                    proposal = tuple(rng.randrange(4) for _ in range(width))
                    candidates = [proposal[:s] + tuple(rng.randrange(4) for _ in range(width - s))
                                  for s in range(certified, width)]
                    reference = select(proposal, certified, candidates)
                    # Fixed-shape inactive rows may disagree arbitrarily and must be ignored.
                    padded = candidates + [tuple(rng.randrange(4) for _ in range(width))
                                           for _ in range(width - len(candidates))]
                    output, count = select_first_mask_complete_branch(
                        torch.tensor(padded), torch.tensor(proposal), torch.tensor(certified))
                    self.assertEqual(tuple(output.tolist()), reference.proposal)
                    self.assertEqual(count.item(), reference.certified_after)


if __name__ == "__main__":
    unittest.main()

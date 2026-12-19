"""CPU regression checks for common-N metrics and historical AR references."""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hf_runtime"))
from generation.timing import common_n_ar_reference, common_n_tpot, prepare_ar_reference

spec = importlib.util.spec_from_file_location("benchmark_timing_test", ROOT / "scripts/benchmark_hf.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def reference(**updates):
    row = dict(id="example", turn_index=0, ar_tpot_ms=10.0,
               prompt_sha256="prompt", output_sha256="output",
               ar_tpot_denominator="N-1")
    row.update(updates)
    return row


class CommonNTimingTests(unittest.TestCase):
    def test_elapsed_interval_uses_all_returned_tokens(self):
        self.assertEqual(common_n_tpot(9.0, 4), 2.25)
        self.assertEqual(common_n_tpot(0.1, 1), 0.1)
        self.assertEqual(common_n_tpot(0.0, 1), 0.0)
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                common_n_tpot(1.0, count)
        for elapsed in (-1, float("nan"), float("inf"), True):
            with self.subTest(elapsed=elapsed), self.assertRaises(ValueError):
                common_n_tpot(elapsed, 10)

    def test_legacy_reference_converts_once_and_retains_source_units(self):
        normalized = common_n_ar_reference(reference(output_tokens=100), 100)
        self.assertAlmostEqual(normalized["ar_tpot_ms"], 9.9)
        self.assertEqual(normalized["ar_tpot_denominator"], "N")
        self.assertEqual(normalized["source_ar_tpot_ms"], 10.0)
        self.assertEqual(normalized["source_ar_tpot_denominator"], "N-1")
        self.assertEqual(normalized["ar_normalization_factor"], 0.99)
        reused = common_n_ar_reference(normalized, 100)
        self.assertEqual(reused["ar_tpot_ms"], normalized["ar_tpot_ms"])
        self.assertEqual(reused["ar_normalization_factor"], 1.0)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            prepare_ar_reference(normalized, "N-1")

    def test_common_n_reference_is_identity_including_single_token(self):
        for count in (1, 100):
            result = common_n_ar_reference(reference(ar_tpot_denominator="N"), count)
            self.assertEqual(result["ar_tpot_ms"], 10.0)
            self.assertEqual(result["ar_normalization_factor"], 1.0)
        with self.assertRaisesRegex(ValueError, "undefined"):
            common_n_ar_reference(reference(), 1)

    def test_missing_and_conflicting_metadata_are_rejected(self):
        row = reference()
        del row["ar_tpot_denominator"]
        with self.assertRaisesRegex(ValueError, "needs ar_tpot_denominator"):
            prepare_ar_reference(row)
        self.assertEqual(prepare_ar_reference(row, "N-1")["ar_tpot_denominator"], "N-1")
        for marker in ("n", "all N returned tokens", 100, None):
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                prepare_ar_reference(reference(ar_tpot_denominator=marker))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            prepare_ar_reference(reference(), "N")

    def test_nested_historical_schema_and_conflicts(self):
        row = {"id": "example", "turn_index": 0, "ar_tpot_denominator": "N-1",
               "value": {"baseline_tpot_ms": 10.0, "prompt_sha256": "prompt",
                         "output_sha256": "output", "output_tokens": 50}}
        self.assertAlmostEqual(common_n_ar_reference(prepare_ar_reference(row), 50)["ar_tpot_ms"], 9.8)
        for key, value in (("ar_tpot_denominator", "N"), ("prompt_sha256", "different"),
                           ("output_tokens", 51)):
            bad = dict(row, **{key: value})
            if key == "ar_tpot_denominator":
                bad["value"] = dict(row["value"], ar_tpot_denominator="N-1")
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Conflicting"):
                prepare_ar_reference(bad)
        with self.assertRaisesRegex(ValueError, "timing fields"):
            prepare_ar_reference(reference(baseline_tpot_ms=9.0))
        with self.assertRaisesRegex(ValueError, "output length"):
            common_n_ar_reference(reference(output_tokens=99), 100)

    def test_conversion_precedes_response_mean(self):
        rows = [common_n_ar_reference(reference(), n) for n in (2, 100)]
        # Unequal response lengths require a separate conversion per response.
        self.assertAlmostEqual(statistics.fmean(row["ar_tpot_ms"] for row in rows), 7.45)

    def test_reference_loader_rejects_duplicates_and_empty_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.jsonl"
            path.write_text(json.dumps(reference()) + "\n")
            values = benchmark.load_ar_reference(path)
            self.assertEqual(values[("example", 0)]["ar_tpot_denominator"], "N-1")
            path.write_text((json.dumps(reference()) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                benchmark.load_ar_reference(path)
            path.write_text("\n")
            with self.assertRaisesRegex(ValueError, "empty"):
                benchmark.load_ar_reference(path)

    def test_cli_rejects_ambiguous_reference_before_gpu_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.jsonl"
            row = reference()
            del row["ar_tpot_denominator"]
            path.write_text(json.dumps(row) + "\n")
            completed = subprocess.run([
                sys.executable, str(ROOT / "scripts/benchmark_hf.py"),
                "--target", "unused", "--draft", "unused", "--dataset", "gsm8k",
                "--output", str(Path(directory) / "output"), "--ar-reference", str(path),
            ], capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 2)
            self.assertIn("Invalid AR reference", completed.stderr)
            self.assertIn("needs ar_tpot_denominator", completed.stderr)
            self.assertNotIn("No module named", completed.stderr)
            self.assertFalse((Path(directory) / "output").exists())

    def test_actual_baseline_function_preserves_prefill_and_n_minus_one_steps(self):
        # Execute the production function with a tiny CPU stand-in. The model,
        # sampler and clock are replaced; its loop and return expression are not.
        tree = ast.parse((ROOT / "hf_runtime/generation/branch_jacobi.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "baseline_tpot")
        node.decorator_list = []
        node.returns = None
        for argument in node.args.args:
            argument.annotation = None
        module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))

        class Tensor:
            def to(self, device):
                return self

            def __getitem__(self, key):
                return self

        class Model:
            def __init__(self, events):
                self.events = events

            def parameters(self):
                yield types.SimpleNamespace(device="cpu")

            def __call__(self, *args, **kwargs):
                self.events.append("model")
                return types.SimpleNamespace(logits=Tensor())

        for count in (1, 4):
            events = []
            times = iter((10.0, 19.0))

            def clock():
                events.append("clock")
                return next(times)

            namespace = {"_new_cache": lambda _: object(), "_sample": lambda *_: Tensor(),
                         "_sync_time": clock, "common_n_tpot": common_n_tpot}
            exec(compile(module, "production_baseline", "exec"), namespace)
            result = namespace["baseline_tpot"](Model(events), Tensor(), count)
            self.assertEqual(result, 9.0 / count)
            self.assertEqual(events, ["model", "clock"] + ["model"] * (count - 1) + ["clock"])


if __name__ == "__main__":
    unittest.main()

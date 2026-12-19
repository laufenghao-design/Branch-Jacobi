"""CPU checks for prompt reuse, generation retry, cohort selection and Table 1."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("data", "scripts")]
from share_prompts import adopt
from build_training_cache import count_loss_tokens
from regenerate import process_shard
from table1 import cells, path, summarize, EXPECTED, TASKS


class TestTable1(unittest.TestCase):
    def test_shared_data(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            prompt = work / "4b/prompts/prompt-0.jsonl"
            prompt.parent.mkdir(parents=True)
            prompt.write_text(json.dumps({"id":"sample", "prompt":"Hi", "prompt_sha256":"sample",
                                         "messages":[{"role":"user","content":"Hi"}]}) + "\n")
            receipt = work / "4b/manifests/prompt_manifest.json"
            receipt.parent.mkdir()
            receipt.write_text(json.dumps({"status":"complete","shards":[
                {"file":prompt.name, "rows":1, "sha256":hashlib.sha256(prompt.read_bytes()).hexdigest()}]}))
            config = {"target_model":{"path":"model/8b"}}
            adopt(work, config)
            link = work / "8b/prompts/prompt-0.jsonl"
            self.assertTrue(link.samefile(prompt))

            class EmptyFirst:
                def generate(self, prompts, options):
                    return [{"text":"yes" if options["temperature"] == 0 else ""}]

            dest = work / "8b/regenerated/shards"
            result = process_shard(EmptyFirst(), link, dest, {"temperature":0.6}, 4, False)
            row = json.loads((dest / result["output_file"]).read_text())
            self.assertEqual(row["generation_recovery"], "greedy_retry")

    def test_training_view(self):
        mask = [0] * 3041 + [1] * 100
        self.assertEqual(count_loss_tokens({"loss_mask": [mask]}), 31)
        self.assertEqual(count_loss_tokens({"loss_mask": mask}, 8192), 100)
        for rows, expected in [(2327981, 872994), (2326917, 872592)]:
            batches = (rows + 7) // 8
            self.assertEqual((batches // 2) * 6, expected)

    def test_matrix(self):
        models = ["4b", "8b"]
        self.assertEqual(len(set(cells(models))), 140)
        frozen = json.loads((ROOT / "configs/benchmarks.json").read_text())
        for task, n in zip(TASKS, EXPECTED):
            self.assertEqual(len(frozen[task]), n // 2 if task == "mt-bench" else n)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for size, temp, passes, task in cells(models):
                folder = path(out, size, temp, passes, task)
                folder.mkdir(parents=True)
                idx = TASKS.index(task)
                values = dict(responses=EXPECTED[idx], mean_ar_tpot_ms=2**idx,
                              mean_tpot_ms=1, mean_aal=idx+1)
                (folder / "summary.json").write_text(json.dumps(values))
                (folder / "SUCCESS").touch()
            with summarize(out, models).open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 20)
            self.assertAlmostEqual(float(rows[0]["avg_speedup"]), 8)
            self.assertEqual(float(rows[0]["avg_aal"]), 4)

    def test_paper_checkpoint_names(self):
        catalog = json.loads((ROOT / "configs/checkpoints.json").read_text())
        for key, record in catalog.items():
            target, subset, *_ = key.split("/")
            self.assertEqual(target, record["target"].split("/")[-1].lower())
            self.assertEqual(subset, record["training_set"])
            config = json.loads((ROOT / record["draft_config"]).read_text())
            self.assertEqual(config["num_hidden_layers"], record["depth"])
            self.assertEqual(config["block_size"], record["train_block_size"])
            self.assertEqual(len(config["layer_types"]), record["depth"])

    def test_command_paths(self):
        import subprocess
        import shlex
        commands = subprocess.check_output(
            [sys.executable, str(ROOT / "scripts/table1.py"), "--dry-run"],
            cwd=ROOT, text=True).splitlines()
        self.assertEqual(len(set(commands)), 140)
        for command in commands:
            parts = shlex.split(command)
            draft = parts[parts.index("--draft") + 1]
            self.assertIn(draft, ("weights/qwen3-4b/full", "weights/qwen3-8b/full"))
            passes = parts[parts.index("--passes") + 1]
            self.assertIn(f"/passes-{passes}/", parts[parts.index("--output") + 1])

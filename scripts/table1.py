"""Run the Branch-Jacobi cells in Table 1 and summarize completed runs."""
import argparse
import csv
import json
import shlex
import statistics as stats
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("gsm8k", "math500", "aime25", "humaneval", "mbpp", "livecodebench", "mt-bench")
EXPECTED = (128, 128, 30, 164, 128, 128, 160)


def cells(models):
    for size in models:
        for temp in (0, 1):
            for passes in range(1, 6):
                for task in TASKS:
                    yield size, temp, passes, task


def path(out, size, temp, passes, task):
    return out / f"qwen3-{size}" / f"temperature-{temp}" / f"passes-{passes}" / task


def summarize(out, models):
    groups = {}
    for size, temp, passes, task in cells(models):
        folder = path(out, size, temp, passes, task)
        if not (folder / "SUCCESS").is_file():
            raise ValueError(f"Incomplete evaluation in {folder}")
        summary = json.loads((folder / "summary.json").read_text())
        if summary["responses"] != EXPECTED[TASKS.index(task)]:
            raise ValueError(f"Unexpected number of responses in {folder}")
        speed = summary["mean_ar_tpot_ms"] / summary["mean_tpot_ms"]
        groups.setdefault((size, temp, passes), []).append((speed, summary["mean_aal"]))
    dest = out / ("table1.csv" if len(models) == 2 else f"table1_{models[0]}.csv")
    with dest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "temperature", "passes"] +
                        [f"{ds}_{k}" for ds in (*TASKS, "avg") for k in ("speedup", "aal")])
        for key, values in groups.items():
            speeds, aals = zip(*values)
            avg = stats.geometric_mean(speeds), stats.fmean(aals)
            writer.writerow([f"Qwen3-{key[0].upper()}", *key[1:], *(x for pair in values for x in pair), *avg])
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["4b", "8b", "both"], default="both")
    p.add_argument("--targets", type=Path, default=Path("runs/models"))
    p.add_argument("--drafts", type=Path, default=Path("weights"))
    p.add_argument("--data", type=Path, default=Path("evaluation_data"))
    p.add_argument("--out", type=Path, default=Path("runs/eval"))
    p.add_argument("--summarize", action="store_true", help="Only read existing summaries")
    p.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    a = p.parse_args()
    models = ["4b", "8b"] if a.model == "both" else [a.model]
    if not a.summarize:
        for size, temp, passes, task in cells(models):
            folder = path(a.out, size, temp, passes, task)
            draft = a.drafts / f"qwen3-{size}" / "full"
            if (draft / "epoch-6").is_dir():
                draft /= "epoch-6"
            cmd = [sys.executable, str(ROOT / "scripts/benchmark_hf.py"),
                   "--target", str(a.targets / size), "--draft", str(draft),
                   "--temperature", str(temp), "--passes", str(passes), "--output", str(folder)]
            file = a.data / f"{task}.jsonl"
            cmd.extend(["--dataset-file", str(file)] if file.is_file() else ["--dataset", task])
            if a.dry_run:
                print(shlex.join(cmd))
            elif not (folder / "SUCCESS").is_file():
                subprocess.run(cmd, check=True)
    if not a.dry_run:
        print(summarize(a.out, models))


if __name__ == "__main__":
    main()

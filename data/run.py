"""Small, restartable entry point for the public training-data recipe."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
MODELS = {"4b": "Qwen/Qwen3-4B", "8b": "Qwen/Qwen3-8B"}
MODEL_REVISIONS = {
    "4b": "1cfa9a7208912126459214e8b04321603b3df60c",
    "8b": "b968826d9c46dd6066d109eabc6255188de91218",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("target", "fetch", "prepare", "generate", "assemble", "cache"))
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3", help="CUDA device numbers for response generation")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    work = args.work_dir.expanduser().resolve()
    raw, artifact = work / "raw", work / args.model
    raw.mkdir(parents=True, exist_ok=True)
    artifact.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "configs/data_recipe.json").read_text())
    config["paths"] = {"raw_root": str(raw), "artifact_root": str(artifact)}
    config["target_model"].update(
        repo_id=MODELS[args.model],
        revision=MODEL_REVISIONS[args.model],
        path=str(work / "models" / args.model),
        name=f"Qwen3-{args.model.upper()}",
    )
    config_path = artifact / "recipe.json"
    if args.stage in ("target", "fetch"):
        from huggingface_hub import snapshot_download

        sources = config["sources"] if args.stage == "fetch" else {}
        for key, source in sources.items():
            if key == "nemotron_v2":
                patterns = [f"data/{split}-*.parquet" for split in source["include_splits"]]
            elif key == "codealpaca":
                patterns = [source["file"]]
            elif key == "step_sft":
                patterns = [source["glob"]]
            else:
                raise ValueError(f"Unknown data source: {key}")
            snapshot_download(
                repo_id=source["repo_id"], repo_type="dataset",
                revision=source["revision"],
                local_dir=raw / source["directory"],
                allow_patterns=patterns,
            )
        snapshot_download(
            repo_id=MODELS[args.model],
            revision=config["target_model"]["revision"],
            local_dir=Path(config["target_model"]["path"]),
        )
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    def run(script: str, *extra: str, env: dict[str, str] | None = None) -> None:
        subprocess.run(
            [sys.executable, str(SCRIPTS / script), "--config", str(config_path), *extra],
            check=True, env=env,
        )

    if args.stage == "prepare" and args.model == "8b":
        from share_prompts import adopt
        adopt(work, config)
    elif args.stage == "prepare":
        run("prepare_prompts.py", "--workers", str(args.workers), *(["--resume"] if args.resume else []))
    elif args.stage == "generate":
        gpus = [x.strip() for x in args.gpus.split(",") if x.strip()]
        if not gpus or len(set(gpus)) != len(gpus):
            raise ValueError("--gpus must list distinct device numbers")
        run("plan_gpu_generation.py", "--dp-size", str(len(gpus)))
        jobs = []
        for rank, gpu in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            command = [sys.executable, str(SCRIPTS / "regenerate.py"), "--config", str(config_path),
                       "--dp-size", str(len(gpus)), "--dp-rank", str(rank)]
            if args.resume:
                command.append("--resume")
            jobs.append(subprocess.Popen(command, env=env))
        statuses = [job.wait() for job in jobs]
        if any(status != 0 for status in statuses):
            raise RuntimeError("At least one response-generation worker failed")
    elif args.stage == "assemble":
        run("assemble_training_jsonl.py")
    elif args.stage == "cache":
        run("build_training_cache.py", "--num-proc", str(args.workers))


if __name__ == "__main__":
    main()

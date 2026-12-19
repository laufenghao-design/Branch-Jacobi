#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from pipeline_common import atomic_write_json, canonical_json, load_config, natural_key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and assemble regenerated DFlare shards")
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def iter_joined_rows(prompt_path: Path, regenerated_path: Path):
    """Join one immutable shard by ID so resumed generation may be out of order."""

    regenerated_by_id = {}
    for regenerated in iter_jsonl(regenerated_path):
        row_id = regenerated.get("id")
        if row_id in regenerated_by_id:
            raise RuntimeError(f"Duplicate regenerated ID in {regenerated_path.name}: {row_id}")
        regenerated_by_id[row_id] = regenerated
    for prompt in iter_jsonl(prompt_path):
        regenerated = regenerated_by_id.pop(prompt["id"], None)
        if regenerated is None:
            raise RuntimeError(f"Missing regenerated ID in {regenerated_path.name}: {prompt['id']}")
        if prompt["prompt_sha256"] != regenerated["prompt_sha256"]:
            raise RuntimeError(f"Prompt hash mismatch for {prompt['id']}")
        yield prompt, regenerated
    if regenerated_by_id:
        raise RuntimeError(f"Unexpected regenerated IDs in {regenerated_path.name}")


def main() -> None:
    args = parse_args()
    config, _ = load_config(args.config)
    root = Path(config["paths"]["artifact_root"])
    prompt_paths = sorted((root / "prompts").glob("prompt-*.jsonl"), key=natural_key)
    if not prompt_paths:
        raise RuntimeError("No prepared prompt shards found")
    training_dir = root / "training"
    training_dir.mkdir(parents=True, exist_ok=True)
    training_path = training_dir / "branch_jacobi_regenerated.jsonl"
    provenance_path = training_dir / "branch_jacobi_provenance.jsonl"
    if training_path.exists() or provenance_path.exists():
        raise FileExistsError("Training assembly already exists; refusing to overwrite")
    training_tmp = training_path.with_suffix(training_path.suffix + f".tmp.{os.getpid()}")
    provenance_tmp = provenance_path.with_suffix(provenance_path.suffix + f".tmp.{os.getpid()}")
    training_hash = hashlib.sha256()
    provenance_hash = hashlib.sha256()
    total_rows = 0
    think_tag_rows = 0
    recovered_rows = 0
    source_counts: dict[str, int] = {}

    with training_tmp.open("wb") as training_handle, provenance_tmp.open("wb") as provenance_handle:
        for prompt_path in prompt_paths:
            regenerated_path = root / "regenerated" / "shards" / prompt_path.name.replace(
                "prompt-", "regenerated-", 1
            )
            done_path = regenerated_path.with_suffix(regenerated_path.suffix + ".complete.json")
            if not regenerated_path.is_file() or not done_path.is_file():
                raise RuntimeError(f"Missing completed regenerated shard for {prompt_path.name}")
            shard_rows = 0
            for prompt, regenerated in iter_joined_rows(prompt_path, regenerated_path):
                training_row = {
                    "id": regenerated["id"],
                    "conversations": regenerated["conversations"],
                    "text": regenerated["text"],
                }
                training_line = (canonical_json(training_row) + "\n").encode("utf-8")
                training_handle.write(training_line)
                training_hash.update(training_line)
                provenance_row = {
                    "id": prompt["id"],
                    "source": prompt["source"],
                    "prompt_token_count": prompt["prompt_token_count"],
                    "prompt_sha256": prompt["prompt_sha256"],
                    "response_sha256": regenerated["response_sha256"],
                    "response_contains_think_tag": regenerated["response_contains_think_tag"],
                }
                if "generation_recovery" in regenerated:
                    provenance_row["generation_recovery"] = regenerated[
                        "generation_recovery"
                    ]
                    recovered_rows += 1
                provenance_line = (canonical_json(provenance_row) + "\n").encode("utf-8")
                provenance_handle.write(provenance_line)
                provenance_hash.update(provenance_line)
                dataset_key = prompt["source"]["dataset_key"]
                source_counts[dataset_key] = source_counts.get(dataset_key, 0) + 1
                think_tag_rows += int(regenerated["response_contains_think_tag"])
                total_rows += 1
                shard_rows += 1
            with done_path.open("r", encoding="utf-8") as handle:
                done = json.load(handle)
            if shard_rows != int(done["rows"]):
                raise RuntimeError(f"Completion marker count mismatch: {regenerated_path.name}")
        training_handle.flush()
        provenance_handle.flush()
        os.fsync(training_handle.fileno())
        os.fsync(provenance_handle.fileno())
    os.replace(training_tmp, training_path)
    os.replace(provenance_tmp, provenance_path)
    manifest = {
        "schema_version": 1,
        "status": "complete",
        "recipe_id": config["recipe_id"],
        "rows": total_rows,
        "source_counts": source_counts,
        "response_contains_think_tag_rows": think_tag_rows,
        "generation_recovery_rows": recovered_rows,
        "training_file": {
            "path": str(training_path),
            "size": training_path.stat().st_size,
            "sha256": training_hash.hexdigest(),
            "format": "jsonl:id+conversations+preformatted_text",
        },
        "provenance_file": {
            "path": str(provenance_path),
            "size": provenance_path.stat().st_size,
            "sha256": provenance_hash.hexdigest(),
        },
    }
    atomic_write_json(root / "manifests" / "training_manifest.json", manifest)
    print(canonical_json(manifest))


if __name__ == "__main__":
    main()

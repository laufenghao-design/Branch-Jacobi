#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline_common import atomic_write_json, balanced_shard_assignments, canonical_json, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the deterministic GPU shard assignment plan")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dp-size", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dp_size <= 0:
        raise ValueError("--dp-size must be positive")
    config, _ = load_config(args.config)
    root = Path(config["paths"]["artifact_root"])
    with (root / "manifests" / "prompt_manifest.json").open("r", encoding="utf-8") as handle:
        prompt_manifest = json.load(handle)
    shards = prompt_manifest["shards"]
    assignments = balanced_shard_assignments(shards, args.dp_size)
    ranks = [
        {"dp_rank": rank, "shards": 0, "rows": 0, "prompt_bytes": 0, "files": []}
        for rank in range(args.dp_size)
    ]
    for rank, rank_shards in zip(ranks, assignments):
        for shard in rank_shards:
            rank["shards"] += 1
            rank["rows"] += int(shard["rows"])
            rank["prompt_bytes"] += int(shard["size"])
            rank["files"].append(shard["file"])
    plan = {
        "schema_version": 1,
        "status": "ready_for_gpu_generation",
        "recipe_id": config["recipe_id"],
        "dp_size": args.dp_size,
        "tp_size": int(config["generation"]["tp_size"]),
        "model_path": config["target_model"]["path"],
        "sampling": {
            "temperature": config["generation"]["temperature"],
            "top_p": config["generation"]["top_p"],
            "max_new_tokens": config["generation"]["max_new_tokens"],
            "enable_thinking": False,
            "base_seed": config["generation"]["seed"],
        },
        "total_shards": len(shards),
        "total_rows": sum(rank["rows"] for rank in ranks),
        "ranks": ranks,
    }
    output_path = root / "manifests" / f"gpu_generation_plan_dp{args.dp_size}.json"
    atomic_write_json(output_path, plan)
    summary = {
        "status": plan["status"],
        "path": str(output_path),
        "total_rows": plan["total_rows"],
        "total_shards": plan["total_shards"],
        "ranks": [
            {key: rank[key] for key in ("dp_rank", "shards", "rows", "prompt_bytes")}
            for rank in ranks
        ],
    }
    print(canonical_json(summary))


if __name__ == "__main__":
    main()

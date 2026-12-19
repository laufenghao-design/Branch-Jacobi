#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from pipeline_common import atomic_write_json, canonical_json, load_config, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the SpecForge-compatible token cache")
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-proc", type=int)
    parser.add_argument("--hash-cache-files", action="store_true")
    return parser.parse_args()


def count_loss_tokens(example, length=3072):
    mask = example["loss_mask"]
    if mask and isinstance(mask[0], list):
        mask = mask[0]
    return sum(mask[:length])


def main() -> None:
    args = parse_args()
    config, _ = load_config(args.config)
    root = Path(config["paths"]["artifact_root"])
    training_manifest_path = root / "manifests" / "training_manifest.json"
    if not training_manifest_path.is_file():
        raise FileNotFoundError("Training JSONL assembly has not completed")
    with training_manifest_path.open("r", encoding="utf-8") as handle:
        training_manifest = json.load(handle)
    training_path = Path(training_manifest["training_file"]["path"])
    if sha256_file(training_path) != training_manifest["training_file"]["sha256"]:
        raise RuntimeError("Training JSONL hash differs from its manifest")

    from datasets import Dataset, load_dataset
    from transformers import AutoTokenizer
    from specforge.data.preprocessing import build_eagle3_dataset

    model = config["target_model"]
    cache_config = config["training_cache"]
    tokenizer = AutoTokenizer.from_pretrained(
        model["path"], trust_remote_code=bool(model["trust_remote_code"])
    )
    max_length = int(cache_config["max_length"])
    tokenization_length = int(cache_config["tokenization_length"])
    chat_template = str(cache_config["chat_template"])
    cache_identity = f"{training_path}-{tokenization_length}-{chat_template}-{model['path']}"
    cache_key = hashlib.md5(cache_identity.encode("utf-8")).hexdigest()
    cache_dir = root / "cache" / "processed_dataset"
    cache_dir.mkdir(parents=True, exist_ok=True)
    num_proc = args.num_proc or int(cache_config["default_num_proc"])
    dataset = load_dataset("json", data_files=str(training_path), split="train")
    processed = build_eagle3_dataset(
        dataset=dataset,
        tokenizer=tokenizer,
        chat_template=chat_template,
        max_length=tokenization_length,
        shuffle_seed=int(cache_config["shuffle_seed"]),
        num_proc=num_proc,
        cache_dir=str(cache_dir),
        cache_key=cache_key,
        is_preformatted=bool(cache_config["is_preformatted"]),
        train_only_last_turn=bool(cache_config["train_only_last_turn"]),
        min_loss_tokens=None,
        set_torch_format=False,
    )
    minimum = int(cache_config["minimum_loss_tokens"])
    filter_path = cache_dir / f"{cache_key}_maxlen{max_length}_filter_min_loss_{minimum}.arrow"
    filtered = processed.filter(
        lambda example: count_loss_tokens(example, max_length) >= minimum,
        num_proc=None,
        cache_file_name=str(filter_path),
        desc=f"Filtering sequences with loss tokens < {minimum}",
    )
    if not filter_path.is_file():
        raise RuntimeError(f"Expected filter index cache was not created: {filter_path}")
    shard_paths = [Path(entry["filename"]) for entry in processed.cache_files
                   if Path(entry["filename"]).parent == cache_dir
                   and Path(entry["filename"]).name.startswith(cache_key)]
    if not shard_paths:
        shard_paths = sorted(cache_dir.glob(f"{cache_key}_*_of_*.pkl"))
    if not shard_paths:
        raise RuntimeError(f"Expected {num_proc} cache shards, found {len(shard_paths)}")
    for sample_index in (0, len(filtered) // 2, len(filtered) - 1):
        sample = filtered[sample_index]
        if set(sample) != {"input_ids", "attention_mask", "loss_mask"}:
            raise RuntimeError("Unexpected cache columns")
        lengths = {name: len(sample[name][0]) if isinstance(sample[name][0], list) else len(sample[name]) for name in sample}
        if len(set(lengths.values())) != 1 or next(iter(lengths.values())) > tokenization_length:
            raise RuntimeError(f"Invalid sample shapes: {lengths}")
        if count_loss_tokens(sample, max_length) < minimum:
            raise RuntimeError("Filtered sample violates minimum loss token count")

    def artifact(path: Path) -> dict:
        payload = {"file": path.name, "size": path.stat().st_size}
        if args.hash_cache_files:
            payload["sha256"] = sha256_file(path)
        return payload

    manifest = {
        "schema_version": 1,
        "status": "complete",
        "recipe_id": config["recipe_id"],
        "cache_key": cache_key,
        "cache_identity": cache_identity,
        "path": str(cache_dir),
        "unfiltered_rows": len(processed),
        "filtered_rows": len(filtered),
        "columns": ["input_ids", "attention_mask", "loss_mask"],
        "max_length": max_length,
        "tokenization_length": tokenization_length,
        "minimum_loss_tokens": minimum,
        "chat_template": chat_template,
        "is_preformatted": True,
        "train_only_last_turn": True,
        "shards": [artifact(path) for path in shard_paths],
        "filter": artifact(filter_path),
        "profile_overrides": {
            "train_data": str(training_path),
            "processed_cache": str(cache_dir),
            "processed_cache_key": cache_key,
        },
    }
    atomic_write_json(root / "manifests" / "cache_manifest.json", manifest)
    print(canonical_json(manifest))


if __name__ == "__main__":
    main()

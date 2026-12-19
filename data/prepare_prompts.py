#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Iterator

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from pipeline_common import (
    atomic_write_json,
    canonical_json,
    iter_json_array,
    load_config,
    natural_key,
    sha256_file,
    sha256_text,
)


CODEALPACA_WITH_INPUT = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
"""

CODEALPACA_NO_INPUT = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
"""

_WORKER_TOKENIZER = None
_WORKER_CONFIG: dict[str, Any] | None = None
_WORKER_PROMPT_DIR: Path | None = None
_WORKER_CONFIG_FINGERPRINT: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare source-pinned Branch-Jacobi prompt shards")
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-per-item", type=int)
    parser.add_argument("--max-items", type=int, help="Limit source items (smoke tests only)")
    parser.add_argument("--artifact-root", help="Override artifact root (intended for smoke tests)")
    parser.add_argument(
        "--adopt-existing-compatible",
        action="store_true",
        help="Adopt verified item artifacts after a metadata-only recipe correction",
    )
    return parser.parse_args()


def init_worker(
    config: dict[str, Any], prompt_dir: str, config_fingerprint: str
) -> None:
    global _WORKER_TOKENIZER, _WORKER_CONFIG, _WORKER_PROMPT_DIR, _WORKER_CONFIG_FINGERPRINT
    _WORKER_CONFIG = config
    _WORKER_PROMPT_DIR = Path(prompt_dir)
    _WORKER_CONFIG_FINGERPRINT = config_fingerprint
    model = config["target_model"]
    _WORKER_TOKENIZER = AutoTokenizer.from_pretrained(
        model["path"], trust_remote_code=bool(model["trust_remote_code"])
    )


def normalize_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return "" if value is None else str(value)


def last_supervised_assistant_prompt(
    messages: Any,
) -> tuple[list[dict[str, str]] | None, str | None]:
    if not isinstance(messages, list) or not messages:
        return None, "missing_messages"
    target_index = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            return None, "invalid_message"
        if message.get("role") == "assistant" and int(message.get("loss_mask", 1) or 0) == 1:
            target_index = index
    if target_index is None:
        return None, "missing_supervised_assistant"
    prefix: list[dict[str, str]] = []
    for message in messages[:target_index]:
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            return None, f"unsupported_prompt_role:{role}"
        content = normalize_content(message.get("content"))
        if role == "user" and not content.strip():
            return None, "empty_user_content"
        prefix.append({"role": role, "content": content})
    if not any(message["role"] == "user" for message in prefix):
        return None, "missing_user"
    return prefix, None


def codealpaca_prompt(row: dict[str, Any]) -> tuple[list[dict[str, str]] | None, str | None]:
    instruction = normalize_content(row.get("instruction")).strip()
    input_text = normalize_content(row.get("input")).strip()
    if not instruction:
        return None, "empty_instruction"
    if input_text:
        content = CODEALPACA_WITH_INPUT.format(instruction=instruction, input=input_text)
    else:
        content = CODEALPACA_NO_INPUT.format(instruction=instruction)
    return [{"role": "user", "content": content}], None


def iter_item_rows(item: dict[str, Any]) -> Iterator[tuple[int, dict[str, Any], list[dict[str, str]] | None, str | None]]:
    path = Path(item["path"])
    if item["kind"] == "nemotron":
        row_index = 0
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=1024, columns=["uuid", "messages"]):
            for row in batch.to_pylist():
                messages, error = last_supervised_assistant_prompt(row.get("messages"))
                yield row_index, row, messages, error
                row_index += 1
        return
    if item["kind"] == "step":
        for row_index, row in enumerate(iter_json_array(path)):
            messages, error = last_supervised_assistant_prompt(row.get("conversations"))
            yield row_index, row, messages, error
        return
    if item["kind"] == "codealpaca":
        for row_index, row in enumerate(iter_json_array(path)):
            messages, error = codealpaca_prompt(row)
            yield row_index, row, messages, error
        return
    raise ValueError(f"Unsupported item kind: {item['kind']}")


def stable_row_id(item: dict[str, Any], row_index: int, row: dict[str, Any]) -> str:
    if item["kind"] == "nemotron" and row.get("uuid"):
        local_id = str(row["uuid"])
    else:
        local_id = f"{row_index:08d}"
    return f"{item['dataset_key']}/{item['subset']}/{item['item_id']}/{local_id}"


def render_prompt(messages: list[dict[str, str]]) -> tuple[str, int]:
    prompt = _WORKER_TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    input_ids = _WORKER_TOKENIZER(
        prompt, add_special_tokens=False, truncation=False
    ).input_ids
    return prompt, len(input_ids)


def process_item(
    item: dict[str, Any],
    resume: bool,
    limit_per_item: int | None,
    adopt_existing_compatible: bool,
) -> dict[str, Any]:
    assert _WORKER_CONFIG is not None
    assert _WORKER_PROMPT_DIR is not None
    assert _WORKER_CONFIG_FINGERPRINT is not None
    item_manifest_path = _WORKER_PROMPT_DIR / f"item-{item['item_id']}.json"
    if resume and item_manifest_path.is_file():
        with item_manifest_path.open("r", encoding="utf-8") as handle:
            previous = json.load(handle)
        if previous.get("config_fingerprint") == _WORKER_CONFIG_FINGERPRINT:
            if all((_WORKER_PROMPT_DIR / shard["file"]).is_file() for shard in previous["output_shards"]):
                previous["reused"] = True
                return previous
        if adopt_existing_compatible and previous.get("item") == item:
            source_path = Path(item["path"])
            source_report = previous.get("source_file", {})
            if (
                not source_path.is_file()
                or source_path.stat().st_size != int(source_report.get("size", -1))
            ):
                raise RuntimeError(f"Cannot adopt changed source file: {source_path}")
            for shard in previous.get("output_shards", []):
                shard_path = _WORKER_PROMPT_DIR / shard["file"]
                if (
                    not shard_path.is_file()
                    or shard_path.stat().st_size != int(shard["size"])
                    or sha256_file(shard_path) != shard["sha256"]
                ):
                    raise RuntimeError(f"Cannot adopt changed prompt shard: {shard_path}")
            previous_fingerprint = previous.get("config_fingerprint")
            previous["config_fingerprint"] = _WORKER_CONFIG_FINGERPRINT
            previous["adopted_from_config_fingerprint"] = previous_fingerprint
            previous["adoption_reason"] = (
                "metadata-only correction of the measured Step source count; "
                "all prompt shards were size/hash verified"
            )
            previous["reused"] = True
            atomic_write_json(item_manifest_path, previous)
            return previous

    choices = _WORKER_CONFIG["preprocessing"]
    max_prompt_tokens = int(choices["max_prompt_tokens"])
    rows_per_shard = int(choices["prompt_rows_per_shard"])
    source_path = Path(item["path"])
    source_sha256 = sha256_file(source_path)
    source_size = source_path.stat().st_size
    counts: Counter[str] = Counter()
    output_shards: list[dict[str, Any]] = []
    reject_path = _WORKER_PROMPT_DIR / f"rejected-{item['item_id']}.jsonl"
    reject_tmp = reject_path.with_name(reject_path.name + f".tmp.{os.getpid()}")
    reject_handle = reject_tmp.open("w", encoding="utf-8")
    output_handle = None
    output_tmp: Path | None = None
    output_path: Path | None = None
    shard_rows = 0
    shard_index = 0

    def open_shard() -> None:
        nonlocal output_handle, output_tmp, output_path, shard_rows
        output_path = _WORKER_PROMPT_DIR / (
            f"prompt-{item['item_id']}-part-{shard_index:05d}.jsonl"
        )
        output_tmp = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
        output_handle = output_tmp.open("w", encoding="utf-8")
        shard_rows = 0

    def close_shard() -> None:
        nonlocal output_handle, output_tmp, output_path, shard_rows, shard_index
        if output_handle is None or output_tmp is None or output_path is None:
            return
        output_handle.flush()
        os.fsync(output_handle.fileno())
        output_handle.close()
        os.replace(output_tmp, output_path)
        output_shards.append(
            {
                "file": output_path.name,
                "rows": shard_rows,
                "size": output_path.stat().st_size,
                "sha256": sha256_file(output_path),
            }
        )
        output_handle = None
        shard_index += 1

    try:
        for row_index, row, messages, error in iter_item_rows(item):
            if limit_per_item is not None and counts["source_rows"] >= limit_per_item:
                break
            counts["source_rows"] += 1
            row_id = stable_row_id(item, row_index, row)
            if error is not None or messages is None:
                reason = error or "unknown_prompt_error"
                counts[f"rejected:{reason}"] += 1
                reject_handle.write(
                    canonical_json({"id": row_id, "row_index": row_index, "reason": reason}) + "\n"
                )
                continue
            try:
                prompt, prompt_tokens = render_prompt(messages)
            except Exception as exc:
                reason = f"template_error:{type(exc).__name__}"
                counts[f"rejected:{reason}"] += 1
                reject_handle.write(
                    canonical_json({"id": row_id, "row_index": row_index, "reason": reason}) + "\n"
                )
                continue
            if prompt_tokens > max_prompt_tokens:
                reason = "prompt_too_long"
                counts[f"rejected:{reason}"] += 1
                reject_handle.write(
                    canonical_json(
                        {
                            "id": row_id,
                            "row_index": row_index,
                            "reason": reason,
                            "prompt_tokens": prompt_tokens,
                        }
                    )
                    + "\n"
                )
                continue
            if output_handle is None:
                open_shard()
            record = {
                "id": row_id,
                "messages": messages,
                "prompt": prompt,
                "prompt_token_count": prompt_tokens,
                "prompt_sha256": sha256_text(prompt),
                "source": {
                    "dataset_key": item["dataset_key"],
                    "repo_id": item["repo_id"],
                    "revision": item["revision"],
                    "subset": item["subset"],
                    "file": item["relative_path"],
                    "file_sha256": source_sha256,
                    "row_index": row_index,
                },
            }
            output_handle.write(canonical_json(record) + "\n")
            shard_rows += 1
            counts["accepted_rows"] += 1
            if shard_rows >= rows_per_shard:
                close_shard()
        close_shard()
    finally:
        if output_handle is not None:
            output_handle.close()
        reject_handle.flush()
        os.fsync(reject_handle.fileno())
        reject_handle.close()

    if reject_tmp.stat().st_size:
        os.replace(reject_tmp, reject_path)
        rejected_artifact = {
            "file": reject_path.name,
            "size": reject_path.stat().st_size,
            "sha256": sha256_file(reject_path),
        }
    else:
        reject_tmp.unlink()
        rejected_artifact = None

    report = {
        "schema_version": 1,
        "config_fingerprint": _WORKER_CONFIG_FINGERPRINT,
        "item": item,
        "source_file": {
            "path": str(source_path),
            "size": source_size,
            "sha256": source_sha256,
        },
        "counts": dict(sorted(counts.items())),
        "output_shards": output_shards,
        "rejected_artifact": rejected_artifact,
        "reused": False,
    }
    atomic_write_json(item_manifest_path, report)
    return report


def build_items(config: dict[str, Any]) -> list[dict[str, Any]]:
    root = Path(config["paths"]["raw_root"])
    items: list[dict[str, Any]] = []
    nemotron = config["sources"]["nemotron_v2"]
    nemotron_root = root / nemotron["directory"]
    for split in nemotron["include_splits"]:
        paths = sorted((nemotron_root / "data").glob(f"{split}-*.parquet"), key=natural_key)
        for part_index, path in enumerate(paths):
            items.append(
                {
                    "kind": "nemotron",
                    "dataset_key": "nemotron_v2",
                    "repo_id": nemotron["repo_id"],
                    "revision": nemotron["revision"],
                    "subset": split,
                    "item_id": f"nemotron-{split}-{part_index:05d}",
                    "path": str(path),
                    "relative_path": str(path.relative_to(nemotron_root)),
                }
            )
    codealpaca = config["sources"]["codealpaca"]
    code_root = root / codealpaca["directory"]
    code_path = code_root / codealpaca["file"]
    items.append(
        {
            "kind": "codealpaca",
            "dataset_key": "codealpaca",
            "repo_id": codealpaca["repo_id"],
            "revision": codealpaca["revision"],
            "subset": "train",
            "item_id": "codealpaca-train-00000",
            "path": str(code_path),
            "relative_path": str(code_path.relative_to(code_root)),
        }
    )
    step = config["sources"]["step_sft"]
    step_root = root / step["directory"]
    step_paths = sorted(glob.glob(str(step_root / step["glob"])), key=natural_key)
    for path_string in step_paths:
        path = Path(path_string)
        chunk_number = int(path.stem.split("_")[-1])
        items.append(
            {
                "kind": "step",
                "dataset_key": "step_sft",
                "repo_id": step["repo_id"],
                "revision": step["revision"],
                "subset": "general",
                "item_id": f"step-general-{chunk_number:05d}",
                "path": str(path),
                "relative_path": str(path.relative_to(step_root)),
            }
        )
    if len(step_paths) != 100:
        raise RuntimeError(f"Expected 100 Step JSON chunks, found {len(step_paths)}")
    return items


def expected_counts(config: dict[str, Any]) -> dict[str, int]:
    nemotron = config["sources"]["nemotron_v2"]["expected_rows"]
    return {
        "nemotron_v2/math": int(nemotron["math"]),
        "nemotron_v2/code": int(nemotron["code"]),
        "nemotron_v2/stem": int(nemotron["stem"]),
        "codealpaca/train": int(config["sources"]["codealpaca"]["expected_rows"]),
        "step_sft/general": int(config["sources"]["step_sft"]["expected_rows"]),
    }


def main() -> None:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    config, config_path = load_config(args.config)
    config_fingerprint = sha256_text(canonical_json(config))
    artifact_root = Path(args.artifact_root or config["paths"]["artifact_root"])
    prompt_dir = artifact_root / "prompts"
    manifest_dir = artifact_root / "manifests"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    marker = prompt_dir / "PROMPTS_COMPLETE.json"
    if marker.exists() and not args.resume:
        raise FileExistsError(f"Prompt set already complete: {marker}; use --resume to verify/reuse")

    items = build_items(config)
    if args.max_items is not None:
        if args.max_items <= 0:
            raise ValueError("--max-items must be positive")
        items = items[: args.max_items]
    reports: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(config, str(prompt_dir), config_fingerprint),
    ) as executor:
        futures = {
            executor.submit(
                process_item,
                item,
                args.resume,
                args.limit_per_item,
                args.adopt_existing_compatible,
            ): item
            for item in items
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            report = future.result()
            reports.append(report)
            counts = report["counts"]
            print(
                f"[{completed}/{len(items)}] {item['item_id']}: "
                f"source={counts.get('source_rows', 0)} accepted={counts.get('accepted_rows', 0)}",
                flush=True,
            )

    reports.sort(key=lambda report: natural_key(report["item"]["item_id"]))
    observed: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    shards: list[dict[str, Any]] = []
    for report in reports:
        item = report["item"]
        key = f"{item['dataset_key']}/{item['subset']}"
        observed[key] += int(report["counts"].get("source_rows", 0))
        for reason, count in report["counts"].items():
            if reason.startswith("rejected:"):
                rejected[reason.removeprefix("rejected:")] += int(count)
        for shard in report["output_shards"]:
            shards.append({"item_id": item["item_id"], **shard})

    expected = expected_counts(config)
    if args.limit_per_item is None and dict(observed) != expected:
        raise RuntimeError(f"Source row counts differ from recipe: observed={dict(observed)} expected={expected}")
    total_source = sum(observed.values())
    total_accepted = sum(int(report["counts"].get("accepted_rows", 0)) for report in reports)
    manifest = {
        "schema_version": 1,
        "status": "complete" if args.limit_per_item is None else "smoke_only",
        "recipe_id": config["recipe_id"],
        "config_path": str(config_path),
        "config_fingerprint": config_fingerprint,
        "model_path": config["target_model"]["path"],
        "prompt_policy": config["preprocessing"],
        "source_counts": dict(observed),
        "expected_source_counts": expected,
        "total_source_rows": total_source,
        "total_accepted_rows": total_accepted,
        "total_rejected_rows": total_source - total_accepted,
        "rejected_by_reason": dict(sorted(rejected.items())),
        "items": len(reports),
        "shards": shards,
    }
    manifest_path = manifest_dir / "prompt_manifest.json"
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(marker, {"manifest": str(manifest_path), **manifest})
    print(canonical_json({
        "status": manifest["status"],
        "total_source_rows": total_source,
        "total_accepted_rows": total_accepted,
        "total_rejected_rows": total_source - total_accepted,
        "prompt_shards": len(shards),
        "manifest": str(manifest_path),
    }))


if __name__ == "__main__":
    main()

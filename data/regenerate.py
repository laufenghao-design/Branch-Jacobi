#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from pipeline_common import (
    atomic_write_json,
    balanced_shard_assignments,
    canonical_json,
    count_jsonl,
    load_config,
    natural_key,
    response_end_text,
    sha256_file,
    sha256_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate target-model responses for Branch-Jacobi")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dp-size", type=int, required=True)
    parser.add_argument("--dp-rank", type=int, required=True)
    parser.add_argument("--generate-batch-size", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sample-shards", type=int)
    parser.add_argument("--disable-cuda-graph", action="store_true")
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                yield line_number, json.loads(line)


def extract_text(output: Any) -> str:
    if isinstance(output, dict):
        return str(output.get("text", ""))
    return str(getattr(output, "text", ""))


def generate_batch(engine, prompts: list[str], sampling: dict[str, Any], row_ids: list[str]):
    try:
        outputs = engine.generate(prompts, sampling)
        return outputs if isinstance(outputs, list) else [outputs]
    except Exception as batch_error:
        print(f"Batch generation failed ({type(batch_error).__name__}); retrying individually", flush=True)
        outputs = []
        for row_id, prompt in zip(row_ids, prompts):
            try:
                result = engine.generate([prompt], sampling)
                outputs.append(result[0] if isinstance(result, list) else result)
            except Exception as exc:
                print(f"Generation failed for {row_id}: {type(exc).__name__}: {exc}", flush=True)
                outputs.append(None)
        return outputs


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    result: set[str] = set()
    for _, row in iter_jsonl(path):
        if isinstance(row.get("id"), str):
            result.add(row["id"])
    return result


def compatibility_conversations(
    prompt_messages: list[dict[str, str]], response: str
) -> list[dict[str, str]]:
    """Build the role-restricted audit view; preformatted `text` remains authoritative."""

    last_user = next(
        (message for message in reversed(prompt_messages) if message.get("role") == "user"),
        None,
    )
    if last_user is None:
        raise ValueError("Prompt has no user message")
    conversations: list[dict[str, str]] = []
    if prompt_messages and prompt_messages[0].get("role") == "system":
        system_content = str(prompt_messages[0].get("content", ""))
        if system_content.strip():
            conversations.append({"role": "system", "content": system_content})
    conversations.append({"role": "user", "content": str(last_user.get("content", ""))})
    conversations.append({"role": "assistant", "content": response})
    return conversations


def process_shard(
    engine,
    input_path: Path,
    output_dir: Path,
    sampling: dict[str, Any],
    batch_size: int,
    resume: bool,
) -> dict[str, Any]:
    input_sha256 = sha256_file(input_path)
    final_path = output_dir / input_path.name.replace("prompt-", "regenerated-", 1)
    partial_path = final_path.with_name(final_path.name + ".partial")
    done_path = final_path.with_suffix(final_path.suffix + ".complete.json")
    error_path = final_path.with_suffix(final_path.suffix + ".errors.jsonl")
    expected_rows = count_jsonl(input_path)
    if done_path.is_file() and final_path.is_file():
        with done_path.open("r", encoding="utf-8") as handle:
            done = json.load(handle)
        if done.get("input_sha256") != input_sha256 or done.get("rows") != expected_rows:
            raise RuntimeError(f"Completed shard provenance mismatch: {final_path}")
        return {**done, "reused": True}
    if (partial_path.exists() or error_path.exists()) and not resume:
        raise FileExistsError(f"Partial generation exists for {input_path.name}; use --resume")

    processed = completed_ids(partial_path) if resume else set()
    mode = "a" if processed else "w"
    written = len(processed)
    errors = 0
    response_tokens_reported = 0
    output_dir.mkdir(parents=True, exist_ok=True)

    def flush_batch(records: list[dict[str, Any]], output_handle, error_handle) -> None:
        nonlocal written, errors, response_tokens_reported
        if not records:
            return
        prompts = [record["prompt"] for record in records]
        row_ids = [record["id"] for record in records]
        outputs = generate_batch(engine, prompts, sampling, row_ids)
        if len(outputs) != len(records):
            raise RuntimeError("SGLang returned a different number of outputs than prompts")
        for record, output in zip(records, outputs):
            retried = output is None or not extract_text(output).strip()
            if retried:
                retry = dict(sampling, temperature=0.0, top_p=1.0)
                output = generate_batch(engine, [record["prompt"]], retry, [record["id"]])[0]
            if output is None:
                errors += 1
                error_handle.write(canonical_json({"id": record["id"], "reason": "generation_failed"}) + "\n")
                continue
            response = extract_text(output).strip()
            if not response:
                errors += 1
                error_handle.write(canonical_json({"id": record["id"], "reason": "empty_response"}) + "\n")
                continue
            meta_info = output.get("meta_info", {}) if isinstance(output, dict) else {}
            output_ids = meta_info.get("output_ids") if isinstance(meta_info, dict) else None
            if isinstance(output_ids, list):
                response_tokens_reported += len(output_ids)
            training_text = record["prompt"] + response + response_end_text()
            row = {
                "id": record["id"],
                "conversations": compatibility_conversations(record["messages"], response),
                "text": training_text,
                "prompt_sha256": record["prompt_sha256"],
                "response_sha256": sha256_text(response),
                "response_contains_think_tag": "<think>" in response or "</think>" in response,
            }
            if retried:
                row["generation_recovery"] = "greedy_retry"
            output_handle.write(canonical_json(row) + "\n")
            written += 1
        output_handle.flush()
        error_handle.flush()

    with partial_path.open(mode, encoding="utf-8") as output_handle, error_path.open("w", encoding="utf-8") as error_handle:
        batch: list[dict[str, Any]] = []
        for _, record in iter_jsonl(input_path):
            if record["id"] in processed:
                continue
            batch.append(record)
            if len(batch) >= batch_size:
                flush_batch(batch, output_handle, error_handle)
                batch = []
        flush_batch(batch, output_handle, error_handle)
        output_handle.flush()
        os.fsync(output_handle.fileno())
        error_handle.flush()
        os.fsync(error_handle.fileno())

    if errors or written != expected_rows:
        raise RuntimeError(
            f"Shard incomplete: {input_path.name}: expected={expected_rows} written={written} errors={errors}"
        )
    os.replace(partial_path, final_path)
    if error_path.stat().st_size == 0:
        error_path.unlink()
    report = {
        "schema_version": 1,
        "status": "complete",
        "input_file": input_path.name,
        "input_sha256": input_sha256,
        "output_file": final_path.name,
        "output_sha256": sha256_file(final_path),
        "output_size": final_path.stat().st_size,
        "rows": written,
        "response_tokens_reported": response_tokens_reported,
        "sampling": sampling,
        "reused": False,
    }
    atomic_write_json(done_path, report)
    return report


def main() -> None:
    args = parse_args()
    if args.dp_size <= 0 or args.dp_rank < 0 or args.dp_rank >= args.dp_size:
        raise ValueError("Invalid DP rank/size")
    config, _ = load_config(args.config)
    artifact_root = Path(config["paths"]["artifact_root"])
    prompt_marker = artifact_root / "prompts" / "PROMPTS_COMPLETE.json"
    if not prompt_marker.is_file():
        raise FileNotFoundError(f"Prompt preparation is not complete: {prompt_marker}")
    with prompt_marker.open("r", encoding="utf-8") as handle:
        prompt_manifest = json.load(handle)
    if prompt_manifest.get("status") != "complete":
        raise RuntimeError("Refusing GPU generation from a smoke-only prompt set")
    expected_fingerprint = sha256_text(canonical_json(config))
    if prompt_manifest.get("config_fingerprint") != expected_fingerprint:
        raise RuntimeError("Prompt manifest was built from a different recipe configuration")

    assignment = balanced_shard_assignments(prompt_manifest["shards"], args.dp_size)
    assigned = [artifact_root / "prompts" / shard["file"] for shard in assignment[args.dp_rank]]
    if args.sample_shards is not None:
        assigned = assigned[: args.sample_shards]
    if not assigned:
        print(f"No prompt shards assigned to rank {args.dp_rank}")
        return

    try:
        import sglang as sgl
    except ImportError as exc:
        raise RuntimeError("SGLang is required for the GPU generation stage") from exc
    generation = config["generation"]
    model = config["target_model"]
    engine_kwargs: dict[str, Any] = {
        "model_path": model["path"],
        "tp_size": int(generation["tp_size"]),
        "trust_remote_code": bool(model["trust_remote_code"]),
        "context_length": int(generation["context_length"]),
        "mem_fraction_static": float(generation["mem_fraction_static"]),
        "random_seed": int(generation["seed"]) + args.dp_rank,
    }
    if args.disable_cuda_graph:
        engine_kwargs["disable_cuda_graph"] = True
    print(f"Rank {args.dp_rank}: loading {model['path']} for {len(assigned)} shards", flush=True)
    engine = sgl.Engine(**engine_kwargs)
    sampling = {
        "temperature": float(generation["temperature"]),
        "top_p": float(generation["top_p"]),
        "max_new_tokens": int(generation["max_new_tokens"]),
        "sampling_seed": int(generation["seed"]) + args.dp_rank,
    }
    batch_size = args.generate_batch_size or int(generation["generate_batch_size"])
    output_dir = artifact_root / "regenerated" / "shards"
    reports = []
    try:
        for index, input_path in enumerate(assigned, start=1):
            report = process_shard(
                engine, input_path, output_dir, sampling, batch_size, args.resume
            )
            reports.append(report)
            print(
                f"rank={args.dp_rank} [{index}/{len(assigned)}] {input_path.name}: rows={report['rows']}",
                flush=True,
            )
    finally:
        try:
            engine.shutdown()
        except Exception:
            pass
    rank_manifest = artifact_root / "regenerated" / f"rank-{args.dp_rank:03d}-of-{args.dp_size:03d}.json"
    atomic_write_json(
        rank_manifest,
        {
            "schema_version": 1,
            "status": "complete",
            "dp_rank": args.dp_rank,
            "dp_size": args.dp_size,
            "assigned_shards": len(assigned),
            "rows": sum(report["rows"] for report in reports),
            "reports": reports,
        },
    )


if __name__ == "__main__":
    main()

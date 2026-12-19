#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterator


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    return config, config_path


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def natural_key(path: str | Path) -> list[Any]:
    return [int(piece) if piece.isdigit() else piece for piece in re.split(r"(\d+)", str(path))]


def iter_json_array(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> Iterator[Any]:
    """Stream a top-level JSON array without a third-party parser."""

    decoder = json.JSONDecoder()
    with Path(path).open("r", encoding="utf-8") as handle:
        buffer = ""
        position = 0
        eof = False
        started = False

        def refill() -> None:
            nonlocal buffer, position, eof
            if position:
                buffer = buffer[position:]
                position = 0
            block = handle.read(chunk_size)
            if block:
                buffer += block
            else:
                eof = True

        while True:
            if position >= len(buffer) and not eof:
                refill()
            while position < len(buffer) and buffer[position].isspace():
                position += 1
            if not started:
                if position >= len(buffer) and not eof:
                    refill()
                    continue
                if position >= len(buffer) or buffer[position] != "[":
                    raise ValueError(f"Expected a top-level JSON array in {path}")
                started = True
                position += 1

            while True:
                if position >= len(buffer):
                    if eof:
                        raise ValueError(f"Unterminated JSON array in {path}")
                    refill()
                    continue
                char = buffer[position]
                if char.isspace() or char == ",":
                    position += 1
                    continue
                if char == "]":
                    return
                break

            while True:
                try:
                    value, end = decoder.raw_decode(buffer, position)
                    position = end
                    yield value
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise
                    refill()


def count_jsonl(path: str | Path) -> int:
    with Path(path).open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def response_end_text() -> str:
    return "<|im_end|>\n"


def balanced_shard_assignments(
    shards: list[dict[str, Any]], dp_size: int
) -> list[list[dict[str, Any]]]:
    """Deterministically balance immutable shards by prompt bytes."""

    if dp_size <= 0:
        raise ValueError("dp_size must be positive")
    assignments: list[list[dict[str, Any]]] = [[] for _ in range(dp_size)]
    loads = [0 for _ in range(dp_size)]
    ordered = sorted(
        shards,
        key=lambda shard: (-int(shard["size"]), natural_key(shard["file"])),
    )
    for shard in ordered:
        rank = min(range(dp_size), key=lambda candidate: (loads[candidate], candidate))
        assignments[rank].append(shard)
        loads[rank] += int(shard["size"])
    for rank_shards in assignments:
        rank_shards.sort(key=lambda shard: natural_key(shard["file"]))
    return assignments

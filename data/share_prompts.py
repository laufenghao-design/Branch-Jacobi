"""Reuse the 4B prompt shards in their original order, with an 8B-specific receipt."""
import json
from pathlib import Path

from pipeline_common import atomic_write_json, canonical_json, sha256_file, sha256_text


def adopt(work: Path, config: dict):
    src = work / "4b"
    dst = work / "8b"
    source = src / "manifests/prompt_manifest.json"
    receipt = json.loads(source.read_text())
    if receipt["status"] != "complete":
        raise ValueError("Finish 4B prompt preparation first")
    directory = dst / "prompts"
    directory.mkdir(parents=True, exist_ok=True)
    for row in receipt["shards"]:
        original = src / "prompts" / row["file"]
        link = directory / row["file"]
        if sha256_file(original) != row["sha256"]:
            raise ValueError(f"Changed prompt file {original}")
        if link.is_symlink() and link.resolve() == original.resolve():
            continue
        link.symlink_to(Path("../../4b/prompts") / row["file"])
    receipt.update(config_path=str(dst / "recipe.json"),
                   config_fingerprint=sha256_text(canonical_json(config)),
                   model_path=config["target_model"]["path"],
                   prompt_seed_manifest_sha256=sha256_file(source))
    (dst / "manifests").mkdir(exist_ok=True)
    atomic_write_json(dst / "manifests/prompt_manifest.json", receipt)
    atomic_write_json(directory / "PROMPTS_COMPLETE.json", receipt)
    print("Reused", len(receipt["shards"]), "prompt shards from 4B")

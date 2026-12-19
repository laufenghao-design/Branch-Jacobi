"""Train a DFlash-compatible draft from the generated Arrow cache."""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="Downloaded Qwen3 target directory")
    parser.add_argument("--draft-config", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objective", choices=("branch-jacobi", "moving-anchor", "root-only"), default="branch-jacobi",
                        help="Branch-Jacobi uses moving anchors, D-PACE and prefix CE. "
                             "The two control objectives use DFlash loss with the named query geometry.")
    parser.add_argument("--max-train-rows", type=int, help="Optional row limit for smoke tests. Use the shared subset for 100K experiments.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.04)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--prefix-ce-lambda", type=float, default=0.2)
    parser.add_argument("--dpace-alpha", type=float, default=0.5)
    parser.add_argument("--attention-backend", choices=("flex_attention", "sdpa"), default="flex_attention")
    parser.add_argument("--target-backend", choices=("sglang", "hf"), default="sglang")
    parser.add_argument("--sglang-attention-backend", default="fa3")
    parser.add_argument("--sglang-mem-fraction-static", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# Parse CLI help before importing optional CUDA training dependencies.
if __name__ == "__main__":
    _cli_args = parse_args()


import torch
import torch.distributed as dist
import torch.nn as nn
from datasets import Dataset, concatenate_datasets
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import FullStateDictConfig, MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoConfig

from dflash.model import DFlashDraftModel
from specforge.modeling.target.dflash_target_model import get_dflash_target_model
from specforge.modeling.target.target_utils import TargetEmbeddingsAndHead

from branch_jacobi.training import (
    BranchJacobiTrainingModel,
    MovingAnchorTrainingModel,
)
from branch_jacobi.optimizer import DistributedBF16Optimizer
from branch_jacobi.root_only import RootOnlyTrainingModel


def dataset_from_manifest(path: Path) -> Dataset:
    manifest = json.loads(path.read_text())
    cache_dir = Path(manifest["path"])
    shards = [Dataset.from_file(str(cache_dir / item["file"])) for item in manifest["shards"]]
    dataset = concatenate_datasets(shards)
    index_data = Dataset.from_file(str(cache_dir / manifest["filter"]["file"]))
    if index_data.column_names != ["indices"]:
        raise RuntimeError("Expected a filtered Arrow index cache")
    dataset = dataset.select([int(i) for i in index_data["indices"]])
    dataset.set_format(type="torch")
    return dataset


def collate(rows: list[dict], length: int = 3072) -> dict[str, torch.Tensor]:
    # SpecForge rows can have different lengths, with or without a leading 1.
    return {
        name: nn.utils.rnn.pad_sequence(
            [row[name].reshape(-1)[:length] for row in rows], batch_first=True, padding_value=0
        ) for name in ("input_ids", "attention_mask", "loss_mask")
    }


def save_draft(wrapped: FSDP, config, output: Path, rank: int) -> None:
    with FSDP.state_dict_type(
        wrapped, StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        state = wrapped.state_dict()
    if rank == 0:
        draft_state = {key.split("draft_model.", 1)[1]: value for key, value in state.items()
                       if "draft_model." in key}
        if not draft_state:
            raise RuntimeError("FSDP export contains no draft weights")
        output.mkdir(parents=True, exist_ok=False)
        with torch.device("meta"):
            export_model = DFlashDraftModel(config)
        export_model.save_pretrained(output, state_dict=draft_state, safe_serialization=True)
    dist.barrier()


def main() -> None:
    args = _cli_args if __name__ == "__main__" else parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda", local_rank)

    cache_length = int(json.loads(args.cache_manifest.read_text())["max_length"])
    dataset = dataset_from_manifest(args.cache_manifest)
    if args.max_train_rows:
        dataset = dataset.shuffle(seed=args.seed).select(range(min(args.max_train_rows, len(dataset))))
    sampler = DistributedSampler(dataset, shuffle=True, drop_last=False, seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                        drop_last=False, collate_fn=functools.partial(collate, length=cache_length), pin_memory=True)
    steps_per_epoch = len(loader) // args.accumulation
    if steps_per_epoch < 1:
        raise ValueError("Dataset is smaller than one optimizer step")
    total_steps = steps_per_epoch * args.epochs

    config = AutoConfig.from_pretrained(args.draft_config, local_files_only=True)
    config._attn_implementation = args.attention_backend
    target_kwargs = {}
    if args.target_backend == "sglang":
        target_kwargs = dict(
            attention_backend=args.sglang_attention_backend,
            mem_fraction_static=args.sglang_mem_fraction_static,
            capture_layer_ids=config.dflash_config["target_layer_ids"],
            max_running_requests=args.batch_size,
            max_total_tokens=args.batch_size * cache_length,
        )
    target = get_dflash_target_model(
        pretrained_model_name_or_path=args.target, backend=args.target_backend,
        torch_dtype=torch.bfloat16,
        device="cuda" if args.target_backend == "hf" else None,
        trust_remote_code=False, **target_kwargs,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        draft = DFlashDraftModel(config).to(device=device, dtype=torch.bfloat16)
    target.set_capture_layers(draft.target_layer_ids)
    components = TargetEmbeddingsAndHead.from_pretrained(
        args.target, embed_key="model.embed_tokens.weight", lm_head_key="lm_head.weight",
        device="cuda", dtype=torch.bfloat16, trust_remote_code=False,
    )
    options = dict(
        draft_model=draft, target_lm_head=components.lm_head,
        target_embed_tokens=components.embed_tokens,
        mask_token_id=int(draft.mask_token_id), block_size=int(draft.block_size),
        attention_backend=args.attention_backend, num_anchors=512,
        loss_decay_gamma=7.0, logit_chunk_size=512,
    )
    if args.objective == "branch-jacobi":
        training = BranchJacobiTrainingModel(
            **options, dpace_alpha=args.dpace_alpha,
            prefix_ce_lambda=args.prefix_ce_lambda,
        )
    elif args.objective == "moving-anchor":
        training = MovingAnchorTrainingModel(**options)
    else:
        training = RootOnlyTrainingModel(**options)
    block_names = set(getattr(draft, "_no_split_modules", ()) or ())
    block_classes = {type(module) for module in training.modules()
                     if type(module).__name__ in block_names}
    if not block_classes:
        raise RuntimeError("No draft decoder block class found for FSDP")
    wrapped = FSDP(
        training, use_orig_params=True, device_id=local_rank,
        sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16),
        ignored_modules=[training.lm_head, training.embed_tokens],
        sync_module_states=True,
        auto_wrap_policy=functools.partial(transformer_auto_wrap_policy,
                                           transformer_layer_cls=block_classes),
    )
    optimizer = DistributedBF16Optimizer(
        nn.ModuleDict({"draft_model": draft}), lr=args.learning_rate,
        weight_decay=args.weight_decay, max_grad_norm=args.max_grad_norm,
        total_steps=total_steps, warmup_ratio=args.warmup_ratio,
        process_group=dist.group.WORLD,
    )
    micro_step = 0
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        wrapped.train()
        optimizer.zero_grad()
        for batch_index, batch in enumerate(loader):
            if batch_index >= steps_per_epoch * args.accumulation:
                break
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.no_grad():
                hidden = target.generate_dflash_data(
                    batch["input_ids"], batch["attention_mask"], batch["loss_mask"]
                ).hidden_states
            result = wrapped(
                input_ids=batch["input_ids"], hidden_states=hidden,
                loss_mask=batch["loss_mask"],
                anchor_seed=args.seed + rank * 1_000_000_000 + micro_step,
            )
            (result[0] / args.accumulation).backward()
            if args.objective == "branch-jacobi":
                prefix_loss, _ = wrapped(prefix_query_batch=result[3])
                (args.prefix_ce_lambda * prefix_loss / args.accumulation).backward()
            micro_step += 1
            if micro_step % args.accumulation == 0:
                norm = optimizer.step()
                if rank == 0 and micro_step % (args.accumulation * 100) == 0:
                    print(json.dumps({"epoch": epoch + 1, "step": micro_step // args.accumulation,
                                      "loss": float(result[0]), "grad_norm": float(norm)}), flush=True)
        save_draft(wrapped, config, args.output / f"epoch-{epoch + 1}", rank)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

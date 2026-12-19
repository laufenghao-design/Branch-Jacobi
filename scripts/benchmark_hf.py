"""Single-GPU first-MASK HF evaluation; see README.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hf_runtime"))
from generation.timing import common_n_ar_reference, prepare_ar_reference

COHORT_SIZES = {"gsm8k": 128, "math500": 128, "aime25": 30, "humaneval": 164,
                "mbpp": 128, "livecodebench": 128, "mt-bench": 80}


def token_hash(ids):
    payload = json.dumps([int(token) for token in ids], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def request_seed(namespace, sample_index, turn_index):
    payload = f"{namespace}:{sample_index}:{turn_index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def load_ar_reference(path, source_denominator=None):
    """Fail on ambiguous reference units before loading any CUDA model."""
    references = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (str(row["id"]), int(row["turn_index"]))
        if key in references:
            raise ValueError(f"Duplicate AR reference key: {key}")
        references[key] = prepare_ar_reference(row, source_denominator)
    if not references:
        raise ValueError("AR reference is empty")
    return references


def read_rows(args, tokenizer):
    if args.dataset_file:
        path = Path(args.dataset_file)
        with path.open() as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        receipt = {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    else:
        from model import load_and_process_dataset
        dataset = load_and_process_dataset(args.dataset)
        selection = json.loads((ROOT / "configs/benchmarks.json").read_text())[args.dataset]
        rows = []
        for index, expected in selection[:args.max_samples]:
            row = dataset[index]
            turns = json.dumps(row["turns"], ensure_ascii=False, separators=(",", ":"))
            if hashlib.sha256(turns.encode()).hexdigest() != expected:
                raise ValueError(f"Benchmark changed at {args.dataset} row {index}. Supply the frozen JSONL.")
            rows.append(dict(row, id=f"{args.dataset}:{len(rows)}"))
        receipt = {"dataset": args.dataset, "fingerprint": dataset._fingerprint}
    return rows[:args.max_samples] if args.max_samples else rows, receipt


def prompts(row, tokenizer):
    import torch
    turns = row.get("turns")
    if turns is None and isinstance(row.get("messages"), list):
        turns = [message.get("content") for message in row["messages"]]
    if turns is None and "input_ids" in row:
        yield torch.tensor(row["input_ids"], dtype=torch.long, device="cuda")[None], None
        return
    if not isinstance(turns, list) or not turns or not all(isinstance(x, str) for x in turns):
        raise ValueError("Each row requires turns/messages, or input_ids")
    messages = []
    for turn_index, turn in enumerate(turns):
        messages.append({"role": "user", "content": turn})
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
        if turn_index == 0 and len(turns) == 1 and "input_ids" in row:
            if ids[0].tolist() != row["input_ids"]:
                raise ValueError("Frozen input_ids differ from the tokenizer/template")
        response = yield ids, messages
        messages.append({"role": "assistant", "content": response})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", choices=("gsm8k", "math500", "aime25", "humaneval", "mbpp", "livecodebench", "mt-bench"))
    source.add_argument("--dataset-file", type=Path, help="JSONL with input_ids or turns")
    parser.add_argument("--passes", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--temperature", type=float, choices=(0.0, 1.0), default=0.0)
    parser.add_argument("--max-samples", type=int, help="Default: paper cohort size, or all rows for an unknown filename")
    parser.add_argument("--sample-index-offset", type=int, default=0,
                        help="Global index of row 0 in a sliced file without sample_index fields")
    parser.add_argument("--seed-namespace", help="Original dataset filename if the JSONL was renamed")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eos-token-id", type=int, default=151645)
    parser.add_argument("--ar-reference", type=Path,
                        help="T0 JSONL with matching hashes, AR timing and explicit source denominator")
    parser.add_argument("--ar-reference-denominator", choices=("N", "N-1"),
                        help="Declare source AR TPOT units for every reference row; must agree with row metadata")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; choose a new one")
    if args.max_new_tokens < 1 or (args.max_samples is not None and args.max_samples < 1):
        parser.error("Token and sample limits must be positive")
    if args.sample_index_offset < 0:
        parser.error("Sample index offset must be non-negative")
    if args.ar_reference and args.temperature != 0:
        parser.error("T1 requires fresh AR timing")
    if args.ar_reference_denominator and not args.ar_reference:
        parser.error("--ar-reference-denominator requires --ar-reference")
    reference = {}
    if args.ar_reference:
        try:
            reference = load_ar_reference(args.ar_reference, args.ar_reference_denominator)
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(f"Invalid AR reference: {error}")
    dataset_name = args.dataset or args.dataset_file.stem
    args.max_samples = args.max_samples or COHORT_SIZES.get(dataset_name)
    namespace = args.seed_namespace or (args.dataset_file.name if args.dataset_file else f"{args.dataset}.jsonl")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from generation.branch_jacobi import BranchJacobiGenerator, baseline_tpot
    from model import CascadeGraphRunner, DFlashDraftModel
    from model.fa3_sgl import register_fa3_sgl

    def seed(value):
        random.seed(value)
        torch.manual_seed(value)
        torch.cuda.manual_seed_all(value)

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one GPU")
    seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    implementation = register_fa3_sgl()
    target = AutoModelForCausalLM.from_pretrained(
        args.target, attn_implementation=implementation,
        dtype=torch.bfloat16,
    ).cuda().eval()
    draft = DFlashDraftModel.from_pretrained(
        args.draft, attn_implementation=implementation,
        dtype=torch.bfloat16,
    ).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    if int(draft.block_size) != 16:
        raise ValueError("Paper-aligned evaluation requires block_size=16")
    runner = None
    if args.passes > 1:
        cfg = draft.config
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        runner = CascadeGraphRunner(
            block_size=int(draft.block_size), num_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads, head_dim=head_dim,
            dtype=next(draft.parameters()).dtype,
            device=next(draft.parameters()).device,
            sm_scale=head_dim ** -0.5, causal=False,
        )
        runner._capture(int(draft.block_size) - 2)
        if args.passes >= 3:
            runner._capture(int(draft.block_size) - 3)
    generator = BranchJacobiGenerator(target, draft, args.passes, runner)
    rows, source_receipt = read_rows(args, tokenizer)
    if not rows:
        raise ValueError("Dataset is empty")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps({
        "target": args.target, "draft": args.draft, "source": source_receipt,
        "passes": args.passes, "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens, "seed": args.seed,
        "rule": "consecutive first-MASK checks; complete branch at first mismatch",
        "thinking": False, "eos_token_id": args.eos_token_id,
        "sampling_seed": "sha256(original_filename:global_sample_index:turn_index)[:4], big-endian",
        "seed_namespace": namespace, "sample_index_offset": args.sample_index_offset,
        "proposal_distribution": "greedy delta at T0 and T1; target full-softmax at T1",
        "timing_boundary": "after prefill, root generation and the first draft proposal",
        "speculative_tpot_denominator": "all N returned tokens",
        "ar_tpot_denominator": "N",
        "ar_timing_boundary": "prefill and first token excluded; N-1 measured decode steps",
        "ar_reference": ({"filename": args.ar_reference.name,
                          "sha256": hashlib.sha256(args.ar_reference.read_bytes()).hexdigest(),
                          "declared_source_denominator": args.ar_reference_denominator,
                          "source_denominators": sorted({r["ar_tpot_denominator"] for r in reference.values()}),
                          "normalization": "each matched N-1 reference multiplied by (N-1)/N; N references unchanged"}
                         if args.ar_reference else "fresh per-response timing"),
        "warmup": {"generations": 2, "tokens_each": 256, "seed": 0},
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "transformers": transformers.__version__,
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted((ROOT / "hf_runtime").rglob("*.py"))},
    }, indent=2) + "\n")

    first = next(prompts(rows[0], tokenizer))[0]
    for _ in range(2):
        seed(0)
        generator.generate(first, max_new_tokens=256, temperature=args.temperature)
    if not reference:
        seed(0)
        baseline_tpot(target, first, 256, temperature=args.temperature)
    records = []
    observed_keys = set()
    with (args.output / "records.jsonl").open("w", buffering=1) as handle:
        for i, row in enumerate(rows):
            sample_index = int(row.get("sample_index", args.sample_index_offset + i))
            sample_id = str(row.get("id", sample_index))
            prompt_iter = prompts(row, tokenizer)
            prompt_item = next(prompt_iter)
            turn = 0
            while True:
                ids, _ = prompt_item
                key = (sample_id, turn)
                if key in observed_keys:
                    raise ValueError(f"Duplicate response key: {key}")
                observed_keys.add(key)
                sampling_seed = request_seed(namespace, sample_index, turn)
                seed(sampling_seed)
                result = generator.generate(
                    ids, max_new_tokens=args.max_new_tokens,
                    stop_token_ids=(args.eos_token_id,),
                    temperature=args.temperature,
                )
                generated = result.output_ids[0, result.num_input_tokens:].tolist()
                prompt_sha256, output_sha256 = token_hash(ids[0].tolist()), token_hash(generated)
                if reference:
                    value = reference[key]
                    if value["prompt_sha256"] != prompt_sha256 or value["output_sha256"] != output_sha256:
                        raise ValueError(f"AR reference prompt/output hash mismatch for {key}")
                    ar_receipt = common_n_ar_reference(value, result.num_output_tokens)
                    ar_tpot = ar_receipt["ar_tpot_ms"] / 1000
                else:
                    seed(sampling_seed)
                    ar_tpot = baseline_tpot(target, ids, result.num_output_tokens, args.temperature)
                    ar_receipt = dict(source_ar_tpot_ms=ar_tpot * 1000,
                                      source_ar_tpot_denominator="N", ar_normalization_factor=1.0)
                if result.paper_tpot_seconds <= 0:
                    raise ValueError("Zero-duration generation cannot yield a speedup measurement")
                record = {
                    "row": i, "turn": turn, "input_tokens": result.num_input_tokens,
                    "id": sample_id, "sample_index": sample_index, "turn_index": turn,
                    "sampling_seed": sampling_seed, "generated_ids": generated,
                    "prompt_sha256": prompt_sha256, "output_sha256": output_sha256,
                    "acceptance_lengths": result.acceptance_lengths,
                    "ttft_ms": result.time_to_first_token * 1000,
                    "decode_ms": result.decode_seconds * 1000,
                    "output_tokens": result.num_output_tokens,
                    "aal": result.aal, "verify_steps": len(result.acceptance_lengths),
                    "tpot_ms": result.paper_tpot_seconds * 1000,
                    "ar_tpot_ms": ar_tpot * 1000,
                    "ar_tpot_denominator": "N", "speculative_tpot_denominator": "N",
                    "source_ar_tpot_ms": ar_receipt["source_ar_tpot_ms"],
                    "source_ar_tpot_denominator": ar_receipt["source_ar_tpot_denominator"],
                    "ar_normalization_factor": ar_receipt["ar_normalization_factor"],
                    "speedup": ar_tpot / result.paper_tpot_seconds,
                }
                handle.write(json.dumps(record) + "\n")
                records.append(record)
                text = tokenizer.decode(
                    result.output_ids[0, result.num_input_tokens:], skip_special_tokens=True,
                )
                try:
                    prompt_item = prompt_iter.send(text)
                    turn += 1
                except StopIteration:
                    break
    summary = {
        "responses": len(records),
        "ar_tpot_denominator": "N", "speculative_tpot_denominator": "N",
        "mean_tpot_ms": statistics.fmean(x["tpot_ms"] for x in records),
        "mean_ar_tpot_ms": statistics.fmean(x["ar_tpot_ms"] for x in records),
        "mean_aal": statistics.fmean(x["aal"] for x in records),
        "ratio_of_mean_tpot_speedup": (
            statistics.fmean(x["ar_tpot_ms"] for x in records) /
            statistics.fmean(x["tpot_ms"] for x in records)
        ),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "SUCCESS").write_text("complete\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

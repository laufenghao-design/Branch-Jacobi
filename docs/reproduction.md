# Reproducing Branch-Jacobi

[Overview](../README.md) · [Table 1 results](results.md) · [Ablation checkpoints](ablations.md)

## Environment

Run commands from the repository root on Linux. Use Python 3.11. The project provides training code under [src/branch_jacobi](../src/branch_jacobi/) and a separate [Hugging Face inference runtime](../hf_runtime/).

The historical training and evaluation environments used different CUDA packages. Use separate environments when reproducing both.

| Stage | Dependencies recorded for the paper |
|:--|:--|
| Training and data | Transformers 4.57.1, SGLang 0.5.6.post2, FlashInfer, PyTorch, Datasets, PyArrow |
| H100 evaluation | PyTorch 2.13.0+cu129, Transformers 5.12.1, FlashInfer 0.6.17, Triton 3.7.1, SGLang kernels 0.4.6.post1+cu129 |

For training, install [DFlash at the original revision](https://github.com/z-lab/dflash/tree/94e4abc5e0c31b67bc1a9d30f1cc34ece28a8756) and [SpecForge](https://github.com/sgl-project/SpecForge) with its DFlash target and preprocessing modules. The target-feature backend defaults to SGLang. For evaluation, the [FA3 adapter](../hf_runtime/model/fa3_sgl.py) imports `flash_attn_varlen_func` from `sgl_kernel.flash_attn`. The CUDA packages must match the driver and GPU.

The versions above are historical references. The combined checkout has passed CPU tests. End-to-end training and inference in a clean CUDA environment remain unverified.

## Training recipe

[Source revisions](../configs/data_recipe.json) · [Prompt preparation](../data/prepare_prompts.py) · [8B prompt reuse](../data/share_prompts.py) · [Training driver](../scripts/train.py)

The full pipeline uses one work directory. Choose a volume with space for raw files, regenerated responses, Arrow caches and checkpoints. If the public data host requires authentication, use the host's usual login before fetching the sources.

| Stage in `data/run.py` | Output |
|:--|:--|
| `target` | Target model only, under `$WORK/models/{4b,8b}` |
| `fetch` | Raw source files and the selected target model |
| `prepare` | Formatted 4B prompts, or links to those exact shards for 8B |
| `generate` | Target-specific responses |
| `assemble` | Joined training and provenance JSONL files |
| `cache` | Tokenized shards, filtered row indices and a training manifest |

To run one stage, choose the stage name and model. Complete 4B prompt preparation before preparing 8B. After interruption, `--resume` can be used for `prepare` and `generate`.

```bash
export WORK="$PWD/runs"
python data/run.py fetch --model 4b --work-dir "$WORK"
python data/run.py prepare --model 4b --work-dir "$WORK" --workers 8
python data/run.py generate --model 4b --work-dir "$WORK" --gpus 0,1,2,3
python data/run.py assemble --model 4b --work-dir "$WORK"
python data/run.py cache --model 4b --work-dir "$WORK" --workers 8
```

The full-data run retained 2,480,285 prompts in 281 shards. The pipeline caps each rendered prompt at 8,160 tokens, disables thinking and generates up to 2,048 new tokens with temperature 0.6, top-p 1 and seed 42. Empty responses receive a greedy retry. Only the regenerated answer is supervised.

The training view truncates the 8,192-token cache to 3,072 tokens and keeps at least 32 supervised tokens per example. The original 4B and 8B runs used 2,327,981 and 2,326,917 examples. Sampling can change response lengths even with identical prompts. For example, an 8B rebuild retained 2,326,768 examples. The pinned public 4B target revision has not been matched byte-for-byte to the original target.

| Hyperparameter | Full-data setting |
|:--|:--|
| Draft architecture | Three layers, block size 16, 512 anchors per sequence |
| Training objective | Moving-anchor suffix loss with D-PACE α = 0.5 and causal prefix CE λ = 0.2 |
| Optimization | AdamW, peak LR 0.0006, cosine decay, 4% warmup, zero weight decay |
| Effective batch | Four ranks × two examples × two accumulation steps = 16 |
| Schedule | Six epochs, BF16, seed 42 |

The final checkpoint for each model is under `$WORK/checkpoints/qwen3-{4b,8b}/full/epoch-6/`. Pass `--drafts "$WORK/checkpoints"` to the Table 1 driver to select these exports.

## Evaluation

The [multi-pass generator](../hf_runtime/generation/branch_jacobi.py) keeps the same draft checkpoint across all five budgets. `--passes 1` runs the initial proposal only. `--passes 3` adds two packed refinement passes. The target then verifies one linear proposal.

The driver checks `evaluation_data/` for each dataset first. To use a different directory, supply `--data PATH`. A single benchmark also accepts `--dataset-file evaluation_data/math500.jsonl`. The local JSONL format stores one or two user turns in `turns` or `messages`. For MT-Bench, the second prompt includes the model's own first answer.

When local files are absent, the [public dataset loader](../hf_runtime/model/utils.py) uses the row indices and turn hashes in [benchmarks.json](../configs/benchmarks.json). An upstream dataset change can cause a hash mismatch. Use the matching frozen rows in that case.

| Benchmarks | Responses per model, temperature and pass budget |
|:--|--:|
| GSM8K, MATH-500, MBPP and LiveCodeBench | 128 each |
| AIME25 | 30 |
| HumanEval | 164 |
| MT-Bench | 80 dialogues × 2 turns |
| **Total** | **866** |

Each result directory contains `manifest.json`, `records.jsonl`, `summary.json` and a `SUCCESS` marker after completion. For example, the greedy 4B three-pass MATH-500 run writes to `qwen3-4b/temperature-0/passes-3/math500/` under the selected output root.

A repeated sweep skips completed directories. If a run was interrupted, move that incomplete cell directory aside before restarting. Choose a fresh output root for different weights, timing settings or hardware. To aggregate existing measurements without launching a GPU job, run

```bash
python scripts/table1.py --summarize --out "$PWD/runs/eval"
```

For one target, add `--model 4b` or `--model 8b`. The output is `table1_4b.csv` or `table1_8b.csv`. The two-target sweep writes `table1.csv`.

## Measurement protocol

Table 1 uses one H100 with BF16, batch size and concurrency one, thinking disabled and up to 2,048 generated tokens. T = 0 is greedy decoding. T = 1 uses deterministic draft proposals and samples from the target posterior.

1. **Time per output token (TPOT).** For each response, divide the measured decode interval by the number of returned tokens, including the first. Timing excludes prefill and first-token generation. Speculative timing also excludes the cache-priming draft proposal. The remaining refinement passes are timed.
2. **Speedup.** Divide mean target-only TPOT by mean speculative TPOT within each benchmark. Report the geometric mean of those seven ratios.
3. **Average acceptance length (AAL, τ).** Include the target bonus token, average across responses within a benchmark, then take the arithmetic mean across benchmarks.

The [Table 1 measurements from the manuscript](results.md) are provided for comparison. Hardware, kernels and sampled responses affect new measurements.

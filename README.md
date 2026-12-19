# Branch-Jacobi

**Prefix-Conditioned Multi-Pass Drafting for Speculative Decoding**

Branch-Jacobi lets a small drafter revise a block of tokens before the target model verifies it. Each refinement pass uses the tokens proposed so far as context for predicting the rest of the block. The target still verifies a single sequence.

With **three draft passes**, Branch-Jacobi speeds up decoding by **4.93× to 6.40×** over autoregressive decoding, depending on the target model and temperature. Each figure is a geometric mean across seven benchmarks.

[Main Results](#main-results) · [Pretrained Weights](#pretrained-weights) · [Evaluation](#evaluation) · [Training](#training) · [Ablation Guide](docs/ablations.md)

## Method Overview

- **Draft in parallel.** A three-layer drafter predicts a block of tokens in one pass. Later positions cannot yet use the tokens selected earlier in that pass.
- **Refine with packed branches.** Each branch keeps a different prefix of the proposal and masks the remaining positions. The drafter processes all branches in one forward pass.
- **Select a complete branch.** The first masked prediction in each branch tells us where the draft first disagrees with the current proposal. Branch-Jacobi keeps the selected branch intact and sends one sequence to the target for verification.

<p align="center">
  <a href="assets/paper/method_overview.png">
    <img src="assets/paper/method_overview.png" alt="Single-pass drafting and Branch-Jacobi. Four prefix-conditioned branches run together, and the first disagreement selects the third branch." width="860">
  </a>
</p>

In panel (c), the first two checks agree with the proposal. The third predicts **w** in place of **z₄**, so the drafter selects **C₃**. The green prefix now includes **w**. The final token **t** remains provisional, and the target decides how many tokens to accept.

## Main Results

**Three passes give the highest average speedup in all four settings.** Five passes give the longest accepted blocks, but the extra drafting time reduces the speedup. Each row uses one fixed checkpoint. The pass budget **F** includes the initial proposal.

| Target | T | F = 1 | F = 2 | F = 3 | F = 4 | F = 5 |
|:--|--:|--:|--:|--:|--:|--:|
| Qwen3-4B | 0 | 5.08× | 6.14× | **6.35×** | 6.20× | 6.13× |
| Qwen3-8B | 0 | 5.23× | 6.15× | **6.40×** | 6.33× | 6.22× |
| Qwen3-4B | 1 | 4.42× | 4.99× | **5.06×** | 5.01× | 4.90× |
| Qwen3-8B | 1 | 4.35× | 4.86× | **4.93×** | 4.88× | 4.79× |

Table 1 reports geometric-mean decode speedup over target-only autoregressive decoding on GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench and MT-Bench. Measurements use one H100, batch size one and block size 16. **T = 0** denotes greedy decoding and **T = 1** denotes sampling.

[Per-benchmark speedup and acceptance length](docs/results.md) · [Measurement protocol](docs/reproduction.md#measurement-protocol)

## Ablation Studies

The target accepts more tokens from a deeper drafter, but the extra layers take time. On GSM8K at three passes, the three-layer drafter reaches **4.78×** speedup and the five-layer drafter reaches **4.65×**. Average acceptance length rises from **6.16** to **6.41 tokens per cycle**.

<p align="center">
  <a href="assets/paper/draft_depth.png"><img src="assets/paper/draft_depth.png" alt="GSM8K speedup versus acceptance length across drafter depths and pass budgets" width="47%"></a>
  <a href="assets/paper/prefix_loss.png"><img src="assets/paper/prefix_loss.png" alt="GSM8K acceptance length versus causal prefix-loss weight for one to five draft passes" width="47%"></a>
</p>

Both panels use the shared 100K training subset and 128 GSM8K prompts. The left panel varies depth and pass budget. The right panel varies the prefix-loss weight **λ** with the drafter fixed at three layers.

See the [ablation guide](docs/ablations.md) for training-query geometry, active branch count, block size and certified-prefix diagnostics.

## Installation

Create a Python 3.11 environment on Linux and install the project from the repository root.

```bash
conda create -n branch-jacobi python=3.11 -y
conda activate branch-jacobi
python -m pip install datasets pyarrow huggingface_hub safetensors
python -m pip install -e .
```

For GPU evaluation, install a CUDA build of PyTorch, Transformers, FlashInfer, Triton and the FlashAttention-3 kernel from `sgl_kernel`. Training also uses DFlash, SpecForge and SGLang. See the [environment notes](docs/reproduction.md#environment) for historical versions and dependencies.

To check the CPU implementation and preview the 140 evaluation commands without loading model weights, run

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests
python scripts/table1.py --dry-run
```

## Pretrained Weights

[**Branch-Jacobi on Hugging Face**](https://huggingface.co/fenghao19/Branch-Jacobi) hosts 15 draft checkpoints. Each drafter requires its matching frozen Qwen3 target. The checkpoints contain inference weights and configuration files. Optimizer and scheduler states are omitted.

| Target model | Draft weights | Local directory | Training steps |
|:--|:--|:--|--:|
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | [4B drafter](https://huggingface.co/fenghao19/Branch-Jacobi/tree/main/qwen3-4b/full) | `weights/qwen3-4b/full/` | 872,994 |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | [8B drafter](https://huggingface.co/fenghao19/Branch-Jacobi/tree/main/qwen3-8b/full) | `weights/qwen3-8b/full/` | 872,592 |

### Download the drafters

Run the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) from the project root. Choose one command below. If the checkpoints are already in `weights/`, skip this step.

```bash
# Quick start with Qwen3-4B
hf download fenghao19/Branch-Jacobi --include "qwen3-4b/full/*" --local-dir weights

# Both full-data drafters for Table 1
hf download fenghao19/Branch-Jacobi --include "qwen3-*/full/*" --local-dir weights

# All 15 drafters, including the 13 ablation checkpoints
hf download fenghao19/Branch-Jacobi --include "qwen3-*/*" --local-dir weights
```

The [100K ablation checkpoints](https://huggingface.co/fenghao19/Branch-Jacobi/tree/main/qwen3-4b/100k) use Qwen3-4B. The λ = 0.4 checkpoint was retrained after the original run reported in Table 4. See the [ablation guide](docs/ablations.md) for the experiment mapping and the [checkpoint catalog](configs/checkpoints.json) for SHA-256 hashes.

### Download the targets

For the [quick start](#try-eight-math-500-prompts), download only Qwen3-4B. For the full Table 1 sweep, download both targets.

```bash
export WORK="$PWD/runs"
python data/run.py target --model 4b --work-dir "$WORK"
python data/run.py target --model 8b --work-dir "$WORK"
```

## Evaluation

### Try eight MATH-500 prompts

Run this example from the repository root with the 4B target and draft checkpoint in place. It uses greedy decoding and three draft passes.

```bash
export WORK="$PWD/runs"
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_hf.py \
  --target "$WORK/models/4b" \
  --draft weights/qwen3-4b/full \
  --dataset math500 --max-samples 8 \
  --temperature 0 --passes 3 \
  --output "$WORK/example"
```

Open `runs/example/summary.json` for speedup and acceptance length, or inspect `records.jsonl` for individual responses.

### Reproduce the Branch-Jacobi rows of Table 1

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/table1.py \
  --targets "$PWD/runs/models" --out "$PWD/runs/eval"
```

The driver evaluates two targets, two temperatures and five pass budgets on seven benchmarks. It measures target-only decoding alongside each run and writes `runs/eval/table1.csv`. Add `--model 4b` or `--model 8b` to evaluate one target. See [evaluation details](docs/reproduction.md#evaluation) for local benchmark files and resuming a sweep.

## Training

### Data Preparation

Qwen3-4B and Qwen3-8B share **2,480,285 prompts**. Each generates its own training responses with thinking disabled. Only the regenerated responses contribute to the training loss.

| Source | Selection | Retained prompts |
|:--|:--|--:|
| [Nemotron Post-Training Dataset v2](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2) | Math, code and STEM | 769,465 |
| [CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) | Instruction and input | 20,022 |
| [Step-3.5-Flash-SFT](https://huggingface.co/datasets/stepfun-ai/Step-3.5-Flash-SFT) | General | 1,690,798 |

The [data recipe](configs/data_recipe.json) pins the source revisions. The preparation script downloads the data, prepares the prompts once, generates both response sets and builds the training caches.

```bash
export WORK="$PWD/runs"
bash scripts/prepare_data.sh "$WORK" 0,1,2,3
```

### Train the Drafters

Each training run uses four GPUs for six epochs. The Qwen3 target stays frozen. Moving-anchor training exposes the drafter to different prefix lengths, and a causal prefix loss teaches it to predict tokens at the prefix boundary.

```bash
bash scripts/train.sh 4b "$WORK"
bash scripts/train.sh 8b "$WORK"
```

Evaluate the resulting six-epoch checkpoints with the same Table 1 driver.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/table1.py \
  --targets "$WORK/models" --drafts "$WORK/checkpoints" \
  --out "$WORK/retrained-eval"
```

[Training settings and data stages](docs/reproduction.md#training-recipe) · [Training implementation](src/branch_jacobi/training.py) · [Packed refinement](hf_runtime/generation/packed_refinement.py)

## Acknowledgements

We thank the authors of [DFlash](https://github.com/z-lab/dflash) for the draft architecture, [D²SD](https://github.com/catnanami/D2-SD) for the inference implementation we built on, and [SpecForge](https://github.com/sgl-project/SpecForge) for training and data utilities. We also thank the [Qwen](https://huggingface.co/Qwen) team and the dataset authors for making their work available. See [third-party notices](NOTICE.md) for attribution and licenses.

# Ablation studies

Use the target and training set to locate a checkpoint. Use the evaluation settings to reproduce a particular row. Full-data and 100K drafters are separate models even if the architecture and loss are the same.

## Which checkpoint should I use?

All paths in this table are relative to `weights/qwen3-4b/100k/`. The [checkpoint catalog](../configs/checkpoints.json) contains the corresponding architecture files, training settings and SHA256 hashes.

| Paper | Study | Checkpoint |
|---|---|---|
| Table 3, Figure 4 left | Draft depth and pass budget | `dflash-loss/moving-anchor-depth-{1,2,3,4,5}/` |
| Table 4, Figure 4 center | Prefix-loss weight λ | `branch-jacobi/block-16/lambda-{0.0,0.2,0.4,0.6,0.8,1.0}/` |
| Tables 2, 4 and 5 | Root-only training, five layers | `dflash-loss/root-only-depth-5/` |
| Tables 2 and 5 | Moving-anchor training, five layers | `dflash-loss/moving-anchor-depth-5/` |
| Tables 2 and 6 | Single branch and packed branches | `dflash-loss/moving-anchor-depth-3/` for both |
| Figure 4 left, Tables 10 and 11 | Branch-Jacobi trained on 100K examples | `branch-jacobi/block-16/lambda-0.2/` |
| Table 14 | Block-size sensitivity | `branch-jacobi/block-{8,16}/lambda-0.2/` |

The λ=0.4 checkpoint was retrained for six epochs (35,700 optimizer steps). Table 4 reports the original run. The catalog lists the retrained file under `sha256` and the original file hash under `original_sha256`. The 100K subset comes from the 4B regenerated data. The historical run used seed 42 to sample 100,000 eligible examples before the 3,072-token training filter, yielding 95,210 examples. A row limit on the full training cache does not reproduce that subset.

## How to read a result

- **Draft depth** counts transformer layers in the drafter. The depth study uses moving-anchor queries and DFlash loss. The five-layer root-only model is a separately trained control.
- **Prefix-loss weight λ** scales the causal prefix loss. These drafters use three layers and D-PACE suffix weighting. At λ=0 the suffix uses D-PACE alone. This differs from the three-layer DFlash-loss drafter.
- **Draft-pass budget F** counts the initial proposal plus all refinement passes. Change `--passes` on the same checkpoint. A single pass is an inference setting. It does not imply root-only training.
- **Active branch count K** selects a single refinement branch (K=1) or the packed family (K=14 at the first refinement for B=16). The two settings share a trained drafter.
- **Block size B** in a checkpoint path is the training block size. Report the test block size separately for cross-size runs.
- **Temperature T** belongs to the decoding run. The 100K depth and prefix-loss tables use Qwen3-4B at T=0 on GSM8K and HumanEval. Training-query and branch-count controls use GSM8K.

The training CLI uses `--objective moving-anchor` and `--objective root-only` for the two DFlash-loss controls. `--objective branch-jacobi` selects moving anchors with D-PACE and `--prefix-ce-lambda`. The [architecture files](../configs/drafters/) describe the drafter shape; the objective and training set are separate choices.

## Full-data diagnostics

Figure 4 right (certified prefix length and target acceptance) and Table 12 (first-MASK assembly versus complete-branch selection) use `weights/qwen3-4b/full/`. Neither requires a separate 100K checkpoint.

The current `scripts/table1.py` runner covers full-data measurements. The catalog documents the ablation assets. Historical timing for the prefix-loss sweep used a per-row CUDA graph, while the depth sweep used batched ragged refinement. The dedicated ablation runners, including K=1 and train/test block-size changes, are outside the Table 1 driver.

## Certified prefix length and target acceptance

<p align="center">
  <a href="../assets/paper/certified_prefix.png">
    <img src="../assets/paper/certified_prefix.png" alt="Expected target-accepted draft tokens at each certified prefix length for one through five passes on MATH-500" width="480">
  </a>
</p>

A longer certified prefix generally corresponds to more accepted draft tokens. The two counts measure different decisions. The drafter certifies a prefix against its own predictions, and the target verifies the proposal. In this panel, **c** counts certified positions and **a** counts accepted draft tokens before the target bonus. The plot groups verification cycles by **c** and shows 95% response-bootstrap intervals on 128 MATH-500 prompts with the full-data Qwen3-4B drafter at T = 0.

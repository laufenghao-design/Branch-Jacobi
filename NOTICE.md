# Upstream code and dependencies

- `hf_runtime/model/` and portions of `hf_runtime/generation/` derive from [D²SD](https://github.com/catnanami/D2-SD), distributed under Apache-2.0. The copied license is `licenses/D2SD-APACHE-2.0.txt`. Branch-Jacobi-specific generation and model changes are retained here.
- The draft architecture and its baseline training conventions derive from [DFlash](https://github.com/z-lab/dflash), distributed under MIT. The copied license is `licenses/DFLASH-MIT.txt`. DFlash is an external install dependency, not vendored in this directory.
- [SpecForge](https://github.com/sgl-project/SpecForge), PyTorch, Transformers, Datasets, SGLang, FlashInfer, and SGL kernels are external install dependencies and are not vendored.

The `data/` recipe generates new artifacts from public datasets. Dataset and model licenses remain with their respective owners.

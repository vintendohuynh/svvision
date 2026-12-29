# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

SVVision applies SVDiff-style spectral-shift fine-tuning to a torchvision ViT-B/16 on CIFAR-100, and compares it with LoRA, full fine-tuning and a linear probe.

## Commands

```bash
pip install -e ".[dev]"        # Python 3.10+
ruff check .                   # lint (line length 110); CI does not run a formatter
pytest                         # full suite, about 35 s on CPU
pytest -m "not slow"           # skips tests that build a full ViT-B/16, about 3 s
pytest tests/test_layers.py::test_gradients_reach_delta   # single test

svvision train configs/svvision_all.yaml [--epochs N] [--batch-size N]
svvision scale runs/svvision_all.pt
svvision merge                 # trains two half-CIFAR models, then merges them
svvision baselines             # k-NN / logistic regression; needs scikit-learn
svvision plot                  # redraws docs/figures from results/
```

CI runs `ruff check .` and `pytest -v` on Python 3.10 and 3.12 with CPU-only PyTorch.

Tests and `plot` need no GPU, dataset or pretrained weights. `train`, `scale`, `merge` and `baselines` download CIFAR-100 and the ImageNet weights, and training needs a CUDA GPU with about 12 GB. `scripts/run_all.sh` reproduces every README number (about 7 GPU-hours).

## Architecture

`cli.py` → `engine.run_experiment` → `models.build_vit_model` → `adapt_vit`, which freezes the ViT and swaps modules in place for the wrappers in `layers.py`. Imports inside `cli.py` commands are deliberately lazy.

**Wrappers (`layers.py`).** Each one rebuilds its full weight on every forward pass. The attention wrappers share `_WrappedMHA`, which splits the packed `in_proj_weight` into Q, K, V and out; a new attention method only needs to implement `_reconstruct`. Things other code relies on:
- A wrapper must equal the layer it wraps at initialisation (zero `delta`, zero LoRA `B`). `top_k` is the exception, since truncation also discards part of the pretrained weight.
- Frozen tensors are buffers or `requires_grad=False` parameters. The optimizer groups, parameter counts and compact checkpoints all select tensors by `requires_grad`.
- Spectral parameters have names starting with `delta`; `analysis.merge_spectral_shifts` finds them by that prefix.
- The classifier is always `model.heads.head`. The optimizer, parameter counts and head splicing depend on that path.

**Compact checkpoints (`engine.py`).** A checkpoint holds only the trainable tensors plus the config. Loading rebuilds the model from the config and the pretrained weights and recomputes the SVD, so changing how a model is built, or renaming its parameters or `ExperimentConfig` fields, breaks existing `.pt` files.

**Config.** YAML keys map directly to `ExperimentConfig` fields, and unknown keys raise an error. Learning rates and weight decay left unset fall back to `DEFAULT_HPARAMS`, keyed by method. A config's `name` must match its filename (tested) and also names the checkpoint. Adding a method means updating `METHODS`, `adapt_vit`, `DEFAULT_HPARAMS` and `plots.FAMILY`.

**Merging.** `merge` trains on classes 0–49 and 50–99 with labels not renumbered and a full 100-way head. The merged model takes its head from model A, so model B's rows must then be copied in with `splice_head_rows`.

## Results are tracked in git

`results/*.json` and `docs/figures/*.png` are the source of the README's numbers and plots. `train` and `merge` **append** to `results/runs.json`, and `scale`, `merge` and `baselines` overwrite their own JSON files. For trial runs, pass `--results-dir` with a scratch path; otherwise the extra rows show up in the figures. Use a scratch `--output-dir` too if you want to keep an existing checkpoint of the same name.

"Test top-1" is the best test accuracy over the epochs of a single seed, with no validation split. The slow tests in `tests/test_models.py` pin the parameter counts reported in the README.

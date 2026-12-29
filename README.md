# SVVision

**Spectral-shift fine-tuning for Vision Transformers.**

[![CI](https://github.com/vintendohuynh/svvision/actions/workflows/ci.yml/badge.svg)](https://github.com/vintendohuynh/svvision/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vintendohuynh/svvision/blob/main/notebooks/svdiff_annotated.ipynb)

[SVDiff](https://arxiv.org/abs/2303.11305) (Han et al., 2023) fine-tunes diffusion models by
learning only a shift of each weight matrix's singular values. SVVision applies the same idea to
a ViT-B/16 image classifier and compares it with LoRA, full fine-tuning and a linear probe on
CIFAR-100.

On CIFAR-100, SVVision reaches **87.3%** top-1 while training **55K** backbone parameters.
Full fine-tuning reaches 89.0% and trains 85.8M, about 1,550 times as many.

![Accuracy vs. trainable backbone parameters](docs/figures/accuracy_vs_params.png)

## How it works

Every adapted weight matrix is decomposed once, and only a shift `δ` of its singular values is
trained:

```
W  = U diag(σ) Vᵀ                         (computed once from the pretrained weights)
W' = U diag(ReLU(σ + s·δ)) Vᵀ             (δ is trained; U, σ, V stay frozen)
```

`s` is 1 during training. Changing it at inference strengthens or weakens the fine-tune
without retraining. Because every shift lives on the same fixed basis, two separately trained
models can be merged by adding their shifts (SVDiff Eq. 4–5).

In ViT-B/16 this is applied to the Q, K, V and output projections of every attention block
and to both MLP layers: 768 numbers per matrix, 72 matrices, 55,296 parameters. The new
classification head is trained as usual.

## Results

CIFAR-100 resized to 224×224, ImageNet-1k pretrained ViT-B/16, 5 epochs, batch size 128,
AdamW with a cosine schedule, seed 42, one Colab GPU.

| Method | Test top-1 | Trainable backbone params | Checkpoint | Peak VRAM |
|---|---:|---:|---:|---:|
| Linear probe | 81.47% | 0 | 302 KB | 1.1 GB |
| **SVVision** (all layers) | **87.32%** | **55,296** | **541 KB** | 10.9 GB |
| SVVision (attention only) | 86.77% | 36,864 | 461 KB | 8.4 GB |
| SVVision (MLP only) | 86.71% | 18,432 | 381 KB | 8.6 GB |
| LoRA, rank 1 | 87.81% | 165,888 | 995 KB | 10.6 GB |
| LoRA, rank 8 | 88.76% | 1,327,104 | 5.4 MB | 10.3 GB |
| Full fine-tune | 88.95% | 85,798,656 | 328 MB | 10.1 GB |

Checkpoints hold only the trained tensors (shifts or LoRA factors, plus the head).

Classical baselines on frozen ViT features: 1-NN 72.55%, 5-NN 73.86%, logistic regression
78.86%.

![Test accuracy by epoch](docs/figures/training_curves.png)

### What else the shifts allow

**Scaling at inference.** Scaling the learned shifts by `s` without retraining peaks at the
trained value and falls off gently on either side, as SVDiff Appendix E.3 describes.

![Spectral shift scaling](docs/figures/spectral_scaling.png)

**Merging.** Two models trained on disjoint halves of CIFAR-100 (classes 0–49 and 50–99) each
score about 45% on all 100 classes. Adding their shifts and joining their heads gives one model
that scores **78.84%**, with no further training.

| Model | Accuracy on all 100 classes |
|---|---:|
| Split A only (classes 0–49) | 45.62% |
| Split B only (classes 50–99) | 45.07% |
| Merged (`δ_A + δ_B`) | 78.84% |

**Truncation.** Keeping only the top-k singular values of each matrix shrinks the adapter
further. k=256 costs 1.4 points; k=64 breaks the model, because truncating also throws away the
rest of the pretrained weight matrix, not just the trainable part.

![Top-k ablation](docs/figures/topk_ablation.png)

**Caveats.** Each number above is a single run with one seed. "Test top-1" is the best test
accuracy over the 5 epochs; these runs had no separate validation split. Treat gaps under about
half a point as noise. New runs hold out 5,000 training images to choose the epoch and can be
repeated over several seeds (see [Usage](#usage)), so they are not directly comparable with this
table.

## Install

Python 3.10+.

```bash
git clone https://github.com/vintendohuynh/svvision.git
cd svvision
pip install -e ".[dev]"
```

Training needs a CUDA GPU with about 12 GB of memory. Tests and plotting run on a laptop CPU.

## Usage

Each experiment is a YAML file in [`configs/`](configs). Results are appended to
`results/runs.json` and compact checkpoints go to `runs/<name>_seed<seed>.pt`.

```bash
svvision train configs/svvision_all.yaml            # one run
svvision train configs/lora_r8.yaml --epochs 1 --results-dir /tmp/trial   # quick trial
svvision train configs/svvision_all.yaml configs/lora_r1.yaml --seed 42 43 44   # several seeds
svvision scale runs/svvision_all_seed42.pt          # accuracy at several shift scales
svvision merge                                      # Split-CIFAR-100 merging experiment
svvision baselines                                  # k-NN and logistic regression
svvision plot                                       # redraw docs/figures from results/
```

Training holds out 5,000 of the 50,000 training images. The epoch with the best validation
accuracy is the one that is saved, and its test accuracy is the one reported. The held-out images
are the same for every method and seed. `--val-size 0` trains on all 50,000 and reports the best
test accuracy instead, which is how the results above were produced.

`svvision plot` shows the mean and standard deviation across seeds. Once `results/runs.json` has
runs with a validation split, the figures leave out the ones without.

`scripts/run_all.sh` runs everything with three seeds (about 6 GPU-hours of training per seed).

From Python:

```python
from svvision import build_vit_model, count_parameters

model = build_vit_model("svvision", num_classes=100, subset="all")
print(count_parameters(model)["backbone_trainable"])  # 55296
```

**On Colab**, with a GPU runtime:

```python
!git clone -q https://github.com/vintendohuynh/svvision.git
%cd svvision
!pip install -q -e .
!svvision train configs/svvision_all.yaml
```

## Layout

```
src/svvision/
  layers.py      SpectralShiftLinear / SpectralShiftMHA, and LoRA equivalents
  models.py      wrap a torchvision ViT for each method; parameter counts
  data.py        CIFAR-100 loaders, optional class subsets
  engine.py      config, training loop, evaluation, compact checkpoints
  analysis.py    shift scaling and merging
  baselines.py   k-NN / logistic regression on frozen features
  plots.py       README figures
  cli.py         the `svvision` command
configs/         one YAML file per experiment
results/         recorded results (JSON)
notebooks/       the original annotated Colab notebook, with outputs
tests/           unit tests (CPU only)
```

## Tests

```bash
pytest                  # about 30 s on CPU
pytest -m "not slow"    # skip the ones that build a full-size ViT-B/16
```

They check that every wrapper reproduces the original layer at initialisation, that the
parameter counts match the table above, and that merging, scaling and checkpoints behave as
described.

## Background

Started as a course project for ECS 271 at UC Davis.

## References

- L. Han et al. *SVDiff: Compact Parameter Space for Diffusion Fine-Tuning.* ICCV 2023.
  [arXiv:2303.11305](https://arxiv.org/abs/2303.11305)
- E. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
  [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- A. Dosovitskiy et al. *An Image is Worth 16x16 Words.* ICLR 2021.
  [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)

## License

MIT

#!/usr/bin/env bash
# Reproduce every result in the README. Needs a CUDA GPU with ~12 GB
# (the original runs used a Colab GPU and took about 7 hours in total).
set -euo pipefail
cd "$(dirname "$0")/.."

svvision baselines
svvision train configs/linear_probe.yaml configs/full_ft.yaml configs/svvision_all.yaml \
  configs/lora_r1.yaml configs/lora_r8.yaml configs/svvision_attn.yaml \
  configs/svvision_mlp.yaml configs/svvision_k64.yaml configs/svvision_k256.yaml
svvision scale runs/svvision_all.pt
svvision merge
svvision plot

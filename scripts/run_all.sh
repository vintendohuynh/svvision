#!/usr/bin/env bash
# Run every experiment, with several seeds. Needs a CUDA GPU with ~12 GB.
# Training takes about 6 hours per seed on a Colab GPU, so three seeds take about
# 18 hours, plus the baselines and the merge. Fewer seeds: SEEDS="42" scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
read -ra seeds <<< "${SEEDS:-42 43 44}"

svvision baselines
svvision train configs/linear_probe.yaml configs/full_ft.yaml configs/svvision_all.yaml \
  configs/lora_r1.yaml configs/lora_r8.yaml configs/svvision_attn.yaml \
  configs/svvision_mlp.yaml configs/svvision_k64.yaml configs/svvision_k256.yaml \
  --seed "${seeds[@]}"
svvision scale "runs/svvision_all_seed${seeds[0]}.pt"
svvision merge --seed "${seeds[0]}"
svvision plot

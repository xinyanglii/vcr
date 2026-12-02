#!/bin/bash
# Mixed-SNR baseline training: MIAE (Guo2025) + DAAE (Zhou2023)
#
# Both use SNR_ab ~ Uniform[0, 30] dB to match VPQ SNR sweep setup.
#
# Usage:
#   bash scripts/train_baselines.sh              # sequential
#   bash scripts/train_baselines.sh --parallel   # parallel across GPUs

set -e
# shellcheck disable=SC1091
source "$(dirname "$0")/_gpu_scheduler.sh"
init_scheduler "$1"

NW=16  # num workers per job

# MIAE (Guo2025 TWC) — 300ep
run_job "MIAE" \
    python src/train.py experiment=miae_fading data.num_workers=$NW

# DAAE (Zhou2023) — 500ep
run_job "DAAE" \
    python src/train.py experiment=daae_fading data.num_workers=$NW

wait_all
echo "All baseline training complete."

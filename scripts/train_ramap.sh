#!/bin/bash
# RA map VPQ training on synthesized DeepMIMO data.
#
# Each training job uses 4-GPU DDP
# (`trainer.devices=4, strategy=ddp_find_unused_parameters_true` in
# vpq_ramap[_eve].yaml), so jobs are run strictly sequentially. Use
# CUDA_VISIBLE_DEVICES to pick which four GPUs form the pool
# (e.g., `CUDA_VISIBLE_DEVICES=0,1,2,3 bash ...`).
#
# Trains:
#   1. No Eve baseline
#   2. Uncorrelated Eve (wide uncertainty)
#   3. Correlated Eve across a grid of (range, angle) uncertainties
#
# Usage:
#   bash scripts/train_ramap.sh

set -e

# ============================================================
#  No Eve baseline
# ============================================================
echo ">>> No Eve"
python src/train.py experiment=vpq_ramap

# ============================================================
#  Uncorrelated Eve (wide uncertainty)
# ============================================================
echo ">>> Uncorr Eve"
python src/train.py experiment=vpq_ramap_eve \
    data.correlated_eve=false \
    data.eve_range_uncertainty=5 data.eve_angle_uncertainty=10 \
    model.optimizer.lr=1e-4

# ============================================================
#  Correlated Eve with perfect position knowledge (Delta D = 0, Delta Theta = 0):
#  Eve knows Bob's location exactly.
# ============================================================
echo ">>> Corr Eve perfect (r=0 a=0)"
python src/train.py experiment=vpq_ramap_eve \
    data.correlated_eve=true \
    data.eve_range_uncertainty=0 \
    data.eve_angle_uncertainty=0 \
    model.optimizer.lr=1e-4

# ============================================================
#  Correlated Eve sweep over (range_uncertainty, angle_uncertainty)
# ============================================================
for R in 1 3 5 10; do
    for A in 5 10 15; do
        echo ">>> Corr Eve r=$R a=$A"
        python src/train.py experiment=vpq_ramap_eve \
            data.correlated_eve=true \
            data.eve_range_uncertainty=$R \
            data.eve_angle_uncertainty=$A \
            model.optimizer.lr=1e-4
    done
done

echo "All RA map training complete."

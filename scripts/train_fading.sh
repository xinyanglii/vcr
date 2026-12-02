#!/bin/bash
# VPQ training on fading channel (mixed-SNR, SNR_ab ~ Uniform[0, 30] dB).
#
# Trains VPQ W=16,32,64,128,256 under three scenarios:
#   1. No Eve                     — 300ep
#   2. Uncorrelated Eve           — 300ep
#   3. Correlated Eve (two-stage) — 50ep no-eve pretrain + 1000ep adversarial finetune
#
# acc_weight for corr_eve finetune:
#   W=16,32,64 → aw=2.0
#   W=128,256  → aw=4.0
#
# Usage:
#   bash scripts/train_fading.sh              # sequential
#   bash scripts/train_fading.sh --parallel   # parallel across GPUs

set -e
# shellcheck disable=SC1091
source "$(dirname "$0")/_gpu_scheduler.sh"
init_scheduler "$1"

NW=16  # num workers per job

# ============================================================
#  No Eve (300ep)
# ============================================================
for W in 16 32 64 128 256; do
    run_job "No Eve W=$W" \
        python src/train.py experiment=vpq_fading wdim=$W data.num_workers=$NW
done
wait_all

# ============================================================
#  Uncorrelated Eve (300ep)
# ============================================================
for W in 16 32 64 128 256; do
    run_job "Uncorr Eve W=$W" \
        python src/train.py experiment=vpq_fading_eve wdim=$W data.num_workers=$NW
done
wait_all

# ============================================================
#  Correlated Eve — Stage 1: 50ep no_eve pretrain
# ============================================================
for W in 16 32 64 128 256; do
    run_job "Corr Eve pretrain W=$W" \
        python src/train.py experiment=vpq_fading wdim=$W data.num_workers=$NW \
            trainer.max_epochs=50 \
            "hydra.run.dir=\${paths.log_dir}/fading_corr_eve_twostage/noeve_50ep_W${W}"
done
wait_all

# ============================================================
#  Correlated Eve — Stage 2: adversarial finetune
# ============================================================
get_aw() {
    case $1 in
        16|32|64) echo 2.0 ;;
        128|256)  echo 4.0 ;;
        *)        echo 2.0 ;;
    esac
}

# Resuming via ckpt_path restores the stage-1 optimizer state, so both
# optimizers run at 3e-5; the lr=1e-4 override has no effect.
#
# after_steps_no_ab=190000 equals the 950 fine-tune epochs x 200 batches, so the
# encoder pair co-trains with the predictor for the whole fine-tune.
for W in 16 32 64 128 256; do
    AW=$(get_aw $W)
    run_job "Corr Eve finetune W=$W (aw=$AW)" \
        python src/train.py experiment=vpq_fading_eve \
            wdim=$W data.correlated_eve=true data.num_workers=$NW \
            trainer.max_epochs=1000 model.after_steps_no_ab=190000 \
            model.acc_weight="$AW" model.optimizer.lr=1e-4 model.optimizer_eve.lr=1e-4 \
            "ckpt_path=\${paths.log_dir}/fading_corr_eve_twostage/noeve_50ep_W${W}/checkpoints/last.ckpt" \
            "hydra.run.dir=\${paths.log_dir}/fading_corr_eve_twostage/ft_W${W}"
done
wait_all

echo "All fading VPQ training complete."

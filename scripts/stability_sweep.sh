#!/bin/bash
# Stability region of the adversarial VPQ training (Fig. 4, Sec. III-D).
#
# Every run is the correlated-Eve fine-tune recipe of train_fading.sh (1000 epochs),
# started from the 50-epoch no-Eve pretrains
# logs/fading_corr_eve_twostage/noeve_50ep_W*/checkpoints/last.ckpt that
# scripts/train_fading.sh creates. Run that script first.
#
# Resuming via ckpt_path restores the stage-1 optimizer state, so both
# optimizers run at 3e-5; the lr=1e-4 overrides have no effect.
#
# after_steps_no_ab=190000 equals the 950 fine-tune epochs x 200 batches, so the
# encoder pair co-trains with the predictor for the whole fine-tune.
#
#   A. Loss-balance region: lambda_1 x |W|, where lambda_1 is model.acc_weight,
#      the weight on the mismatch term in L_AB = L_ENT + lambda_1 L_MR.
#   B. Leakage weight lambda_2 x4 at |W| = 64 and |W| = 256 (leak_weight=4.0).
#
# Usage:
#   bash scripts/stability_sweep.sh --parallel

set -e
# shellcheck disable=SC1091
source "$(dirname "$0")/_gpu_scheduler.sh"
init_scheduler "$1"

NW=8  # num workers per job; 32 jobs share the machine

# The correlated-Eve fine-tune with the swept knobs as parameters.
#   ft <|W|> <run-name> <acc_weight> <leak_weight> <adaptive> <eve_per_steps> <eve_lr>
ft() {
    local W="$1" name="$2" aw="$3" lw="$4" adapt="$5" tep="$6" elr="$7"
    run_job "$name" \
        python src/train.py experiment=vpq_fading_eve \
            wdim="$W" data.correlated_eve=true data.num_workers=$NW \
            trainer.max_epochs=1000 model.after_steps_no_ab=190000 \
            model.acc_weight="$aw" model.leak_weight="$lw" \
            model.adaptive_leak_weight="$adapt" model.train_eve_per_steps="$tep" \
            model.optimizer.lr=1e-4 model.optimizer_eve.lr="$elr" \
            "ckpt_path=\${paths.log_dir}/fading_corr_eve_twostage/noeve_50ep_W${W}/checkpoints/last.ckpt" \
            "hydra.run.dir=\${paths.log_dir}/stability_sweep/${name}"
}

# ============================================================
#  Axis A: lambda_1 x |W|   (30 runs)
#  Includes the operating points aw=2 for |W|<=64 and aw=4 for |W|>=128.
# ============================================================
for W in 16 32 64 128 256; do
    for AW in 1 2 3 4 6 8; do
        ft "$W" "A_W${W}_aw${AW}" "$AW" 1.0 true 1 1e-4
    done
done
wait_all

# ============================================================
#  Axis B: leakage weight x4   (2 runs)
# ============================================================
for W in 64 256; do
    if [ "$W" -ge 128 ]; then AW=4; else AW=2; fi
    ft "$W" "B_W${W}_lw4" "$AW" 4.0 true 1 1e-4
done
wait_all

echo "stability sweep complete -> logs/stability_sweep/"

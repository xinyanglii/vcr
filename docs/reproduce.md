# Reproducing the paper

Each artifact below lists its steps, outputs and expected values.
All commands run from the repository root, in the environment of the [README](../README.md).
Run the training scripts as they are; they are the recipes behind the published numbers.
All runs use seed 10.

Evaluation reads the newest `last*.ckpt` of each run, never `best.ckpt`, and writes to `results/data/` and `results/figs/`.
`--log-dir` changes the run root of the evaluation scripts.

## Training

| Script | Runs | Run directories |
|---|---|---|
| `bash scripts/train_fading.sh [--parallel]` | VPQ for \|W\| in {16, 32, 64, 128, 256}, four blocks (below) | `logs/fading_no_eve/`, `logs/fading_with_eve/`, `logs/fading_corr_eve_twostage/` |
| `bash scripts/train_baselines.sh [--parallel]` | MIAE (`experiment=miae_fading`), DAAE (`experiment=daae_fading`) | `logs/miae_fading/D8/M8`, `logs/daae_fading/D8` |
| `bash scripts/stability_sweep.sh [--parallel]` | 32 correlated-Eve fine-tunes | `logs/stability_sweep/<name>` |
| `bash scripts/train_ramap.sh` | 15 RA-map runs, \|W\| = 16 | `logs/ramap/W16`, `logs/ramap_eve/...` |

`--parallel` spreads independent jobs over the visible GPUs, one job per GPU.
`CUDA_VISIBLE_DEVICES` restricts the pool.

`train_fading.sh` runs four blocks, each for \|W\| in {16, 32, 64, 128, 256}:

1. No Eve: `experiment=vpq_fading`, 300 epochs, to `logs/fading_no_eve/D8/W<wdim>`.
2. Uncorrelated Eve: `experiment=vpq_fading_eve`, 300 epochs, to `logs/fading_with_eve/D8/correlated_eve=False/W<wdim>`.
3. Correlated Eve, stage 1: a 50-epoch no-Eve pretrain, to `logs/fading_corr_eve_twostage/noeve_50ep_W<wdim>`.
4. Correlated Eve, stage 2: `experiment=vpq_fading_eve` resumed from stage 1 with `data.correlated_eve=true`, 1000 epochs in total, to `logs/fading_corr_eve_twostage/ft_W<wdim>`.
   The mismatch weight lambda_1 (`model.acc_weight`) is 2.0 for \|W\| <= 64 and 4.0 for \|W\| >= 128.

`train_fading.sh` and `train_baselines.sh` pin `data.num_workers=16`, and `stability_sweep.sh` pins 8.
Keep these values: the fading stream is seeded per data-loader worker.

`train_baselines.sh` trains MIAE for 300 epochs and DAAE for 500 epochs.

`stability_sweep.sh` starts from the stage-1 pretrains of `train_fading.sh`, so run that script first.
Axis A is lambda_1 in {1, 2, 3, 4, 6, 8} x \|W\| in {16, ..., 256} (30 runs, `A_W<wdim>_aw<lambda_1>`).
Axis B is the leakage weight lambda_2 x4 at \|W\| = 64 and 256 (`B_W64_lw4`, `B_W256_lw4`).

`train_ramap.sh` trains each run with 4-GPU DDP (`trainer.devices=4`) and runs them one after another, so it takes no `--parallel`.
The runs are no Eve (`logs/ramap/W16`), uncorrelated Eve (Delta D = 5 m, Delta Theta = 10 deg), correlated Eve with perfect position knowledge (0, 0), and the correlated-Eve grid Delta D in {1, 3, 5, 10} m x Delta Theta in {5, 10, 15} deg.
The Eve runs go to `logs/ramap_eve/correlated_eve=<True or False>/eve_range_uncertainty=<Delta D>/eve_angle_uncertainty=<Delta Theta>/W16`.
The script needs `data/O1_28_40m_np` ([data.md](data.md)).

## Fig. 3: training dynamics

```bash
python scripts/plot_convergence.py
```

Output: `results/figs/convergence_fading.pdf`.
The script reads the wandb run files that `train_fading.sh` writes into its run directories, in online or offline mode.

## Fig. 4: stability region

```bash
python scripts/stability_map.py
python scripts/plot_stability_region.py
```

Outputs: `results/data/stability_map.npz`, `results/figs/stability_region.pdf`.
`stability_map.py` prints the verdict tables of axis A and the final C_SK of the axis-B runs, which gives the lambda_2 x4 sentence of Sec. III-D.
Expected axis-B final C_SK: 0.02 bit at \|W\| = 64 and 0.04 bit at \|W\| = 256.

## Figs. 5, 6 and Table III: SNR sweeps

```bash
python scripts/eval_fading.py snr --scenario no_eve
python scripts/eval_fading.py snr --scenario uncorr_eve
python scripts/eval_fading.py snr --scenario corr_eve
python scripts/plot_snr_sweep.py
```

Outputs: `results/data/fading_snr_sweep_<scenario>.npz`, `results/figs/fading_snr_no_eve.pdf` (Fig. 5), `results/figs/fading_snr_corr_eve.pdf` (Fig. 6).
The defaults are SNR_ab in {0, 5, ..., 30} dB, 500 batches per point (about 1M samples) and Eve SNR 0 dB.
The Eve scenarios estimate I(W;Z) and the maximal leakage L_max automatically.
The script prints every method's metrics at every SNR.
Table III lists I(W;V), I(W;Z) and L_max at 20 dB from the `corr_eve` sweep; the L_max floor quoted with it comes from the `uncorr_eve` sweep.

Run the sweeps with the default arguments.
The evaluation draws from one seeded random stream, so subsets (`--wdims`, `--methods`) give different numbers.

Expected values at SNR_ab = 20 dB, in bit/symbol (C_SK = I(W;V) - I(W;Z)):

| Method | I(W;V), no Eve | I(W;V), correlated Eve | I(W;Z) | C_SK | L_max |
|---|---|---|---|---|---|
| VPQ \|W\| = 16 | 2.895 | 1.870 | 0.020 | 1.850 | 0.512 |
| VPQ \|W\| = 32 | 3.604 | 2.275 | 0.046 | 2.229 | 0.867 |
| VPQ \|W\| = 64 | 4.305 | 2.660 | 0.130 | 2.530 | 1.380 |
| VPQ \|W\| = 128 | 5.007 | 3.100 | 0.217 | 2.882 | 1.997 |
| VPQ \|W\| = 256 | 5.699 | 3.509 | 0.285 | 3.224 | 2.451 |
| Conv. KG | 5.902 | 5.902 | 2.215 | 3.687 | 4.712 |
| MIAE | 4.979 | 4.981 | 2.178 | 2.803 | 4.697 |
| DAAE | 4.085 | 4.078 | 1.486 | 2.592 | 4.792 |

## Fig. 7: reconciliation

```bash
python scripts/eval_fading.py kmr
python scripts/plot_kmr.py
```

Outputs: `results/data/fading_kmr_snr20dB.npz`, `results/figs/fading_kmr_snr20dB.pdf`.
`kmr` measures the key mismatch rate of the Reed-Solomon code-offset sketch at target rates 1, 2, 3 and 4 bit/symbol and SNR_ab = 20 dB.
`plot_kmr.py` also reads the three SNR sweeps.

## Table I: quantizer ablation

```bash
python scripts/eval_quantizer_ablation.py
```

Output: `results/data/quantizer_ablation.npz`.
The k-means and guard-band rows come from this script.
The CDF rows are the 20 dB entries of the `corr_eve` sweep for MIAE and DAAE.

## Table II: privacy amplification

```bash
python scripts/eval_pa_comparison.py
```

Output: `results/data/pa_comparison.npz` and printed tables.
The script evaluates 500 batches per method (about 1M samples) at SNR_ab = 20 dB under the correlated Eve.
The tables give:

- the variance sigma^2_{W|Z} of every method,
- the privacy-amplification deficit Delta(N) of eq. (33) at epsilon = 1e-9 for N = 1e3 ... 1e6,
- the block length at which Delta(N) of Conv. KG equals the C_SK gap to VPQ \|W\| = 256.

The last line needs the `corr_eve` sweep.
Expected values: sigma^2_{W|Z} = 4.116 (Conv. KG), 4.125 (MIAE), 5.757 (DAAE); Delta(1e3) = 0.445, 0.445, 0.515; the rates of Conv. KG and VPQ \|W\| = 256 meet near N = 9e2 symbols (gap 0.463 bit/symbol).

## Table IV and Sec. IV-C: RA maps

```bash
python scripts/eval_ramap.py vpq
python scripts/eval_ramap.py kmr --sweep
python scripts/eval_ramap_ci.py
```

Outputs:

- `results/data/ramap_vpq_metrics.npz`: H(W), Pr{W=V}, I_VLB and I_VUB for the 15 cases of Table IV.
- `results/data/ramap_kmr.npz`: the KMR of the Reed-Solomon sketch at target rates 1, 2, 3 and 4 bit/symbol. The message length is floored, so the actual rates are 0.80, 1.87, 2.93 and 4.00 bit/symbol. `--sweep` also prints the highest rate with KMR below 0.1.
- `results/data/ramap_ci.npz`: 95% delta-method intervals for every entry of Table IV, the split sizes (81,672 / 10,209 / 10,209) and the largest half-width.

All three scripts accept `--data-dir`, which replaces the data directory stored in the checkpoints.
`kmr` caches its results in `ramap_kmr.npz`; `--no-cache` recomputes them.

Values printed in the paper (|W| = 16):

| Case | Delta D (m) | Delta Theta (deg) | H(W) | Pr{W=V} | I_VLB | I_VUB |
|---|---|---|---|---|---|---|
| No Eve | - | - | 3.971 | 0.953 | - | - |
| Uncorrelated Eve | - | - | 3.970 | 0.958 | -3.975 | -0.000 |
| Correlated Eve, perfect | 0 | 0 | 3.992 | 0.716 | -3.536 | 0.650 |
| Correlated Eve | 10 | 15 | 3.978 | 0.904 | -3.839 | 0.298 |
| Correlated Eve | 10 | 10 | 3.988 | 0.930 | -3.853 | 0.305 |
| Correlated Eve | 10 | 5 | 3.987 | 0.939 | -3.848 | 0.330 |
| Correlated Eve | 5 | 15 | 3.990 | 0.897 | -3.862 | 0.273 |
| Correlated Eve | 5 | 10 | 3.987 | 0.917 | -3.846 | 0.307 |
| Correlated Eve | 5 | 5 | 3.994 | 0.909 | -3.828 | 0.358 |
| Correlated Eve | 3 | 15 | 3.993 | 0.873 | -3.798 | 0.378 |
| Correlated Eve | 3 | 10 | 3.993 | 0.878 | -3.784 | 0.407 |
| Correlated Eve | 3 | 5 | 3.985 | 0.854 | -3.783 | 0.400 |
| Correlated Eve | 1 | 15 | 3.992 | 0.784 | -3.659 | 0.537 |
| Correlated Eve | 1 | 10 | 3.997 | 0.796 | -3.675 | 0.515 |
| Correlated Eve | 1 | 5 | 3.996 | 0.786 | -3.691 | 0.505 |

The reconciliation sentence of Sec. IV-C gives 2.9 bit/symbol at KMR 0.04 without Eve and 0.8 bit/symbol at KMR 0.10 against the perfect-position Eve.
Sec. IV-C also states that the 95% intervals on Table IV have half-widths of at most 0.02.

A retraining of all 15 models with `train_ramap.sh` gave values within 0.009 bit of the printed H(W), 0.054 of Pr{W=V}, 0.054 bit of I_VLB and 0.105 bit of I_VUB.
Its reconciliation numbers are KMR 0.023 at 2.93 bit/symbol without Eve and KMR 0.186 at 0.80 bit/symbol against the perfect-position Eve; its largest interval half-width is 0.015.

## Fig. 8(a): RA-map examples

```bash
python scripts/plot_ramap_examples.py
```

Output: `results/figs/dm_ramap.pdf`.
The examples depend on the dataset realization ([data.md](data.md)).

## Remark 5: synchronization overhead

```bash
python scripts/sync_overhead.py
```

The script runs on the CPU in a second.
Remark 5 quotes its overheads for a reference clock at 0.05 ppm and 0.1 ppm: 2.2% and 4.4% with analogue beam sweeping, 0.036% and 0.071% with a digital array.

## Compute budget

Times are for one A100, except the RA-map training runs.

| Training run | Time |
|---|---|
| No Eve, per alphabet | 1.1-1.2 h |
| Uncorrelated Eve, per alphabet | 1.7-2.3 h |
| Correlated Eve, stage 1 | 0.1 h |
| Correlated Eve, stage 2 | 3.7 h (\|W\| = 16) to 8.0 h (\|W\| = 256) |
| MIAE | 1.5 h |
| DAAE | 1.1 h |
| Stability sweep, per run | 5.4-8.0 h |
| RA maps, per run (four A100s) | 4.2-4.9 h; about 70 h for the 15 runs |

| Evaluation | Time |
|---|---|
| `eval_fading.py snr`, no Eve | 0.7 h |
| `eval_fading.py snr`, uncorrelated or correlated Eve | 5 h each |
| `eval_fading.py kmr` | 2 min |
| `eval_quantizer_ablation.py` (Table I) | 0.4 h |
| `eval_pa_comparison.py` (Table II) | 0.75 h |
| `eval_ramap.py vpq`, `eval_ramap.py kmr --sweep`, `eval_ramap_ci.py` | 15 min together |
| `stability_map.py`, the plot scripts, `sync_overhead.py` | under a minute each |

## Determinism

Fading training is deterministic under seed 10 on the reference environment: Linux, Python 3.10.16, PyTorch 2.7.1 with CUDA 12.6, NVIDIA A100-SXM4-80GB, and the packages pinned in `requirements.txt`.
Retraining with these scripts reproduces every fading number printed in the paper.
On other GPU models, drivers or library versions, cuDNN and cuBLAS may select different kernels, and the last digits can change.

RA-map training runs 4-GPU DDP with non-deterministic CUDA kernels, so two runs of `train_ramap.sh` give slightly different models; the Table IV section above lists how far one retraining moved.
With `trainer.deterministic=true` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, repeated runs give identical models.

Regenerating the RA-map dataset gives a new random realization ([data.md](data.md)).
The Fig. 8(a) examples and the Table IV values depend on it.

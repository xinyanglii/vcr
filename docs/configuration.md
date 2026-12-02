# Configuration

Training and evaluation use Hydra for configuration and PyTorch Lightning for the loops.
The layout follows the [Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template).

## Entry point

```bash
python src/train.py experiment=<name> [overrides]
```

`src/train.py` trains, then tests the run's own `last.ckpt`.
The paper metrics (I(W;V), I(W;Z), C_SK, reconciliation) come from the scripts in `scripts/`; see [reproduce.md](reproduce.md).

## Config groups

| Directory | Content |
|---|---|
| `configs/experiment/` | One complete training setup per file: `vpq_fading`, `vpq_fading_eve`, `miae_fading`, `daae_fading`, `vpq_ramap`, `vpq_ramap_eve` |
| `configs/model/` | Model and loss settings |
| `configs/data/` | Datamodules `fading` and `ramap` |
| `configs/trainer/` | Lightning trainer (cpu, gpu, ddp, mps) |
| `configs/logger/` | `wandb`, `csv` |
| `configs/callbacks/` | Checkpointing and progress bars |
| `configs/paths/` | `data_dir`, `log_dir` |
| `configs/hydra/` | Hydra run settings |

## Run directories

Each experiment config sets `hydra.run.dir`, which fixes the run directory under `logs/`.
The evaluation scripts find checkpoints by these paths; `--log-dir` changes the root.

| Experiment | Run directory |
|---|---|
| `vpq_fading` | `logs/fading_no_eve/D8/W<wdim>` |
| `vpq_fading_eve` | `logs/fading_with_eve/D8/correlated_eve=<True or False>/W<wdim>` |
| `miae_fading` | `logs/miae_fading/D8/M8` |
| `daae_fading` | `logs/daae_fading/D8` |
| `vpq_ramap` | `logs/ramap/W<wdim>` |
| `vpq_ramap_eve` | `logs/ramap_eve/correlated_eve=<True or False>/eve_range_uncertainty=<Delta D>/eve_angle_uncertainty=<Delta Theta>/W<wdim>` |

The training scripts override `hydra.run.dir` for the correlated-Eve fading runs (`logs/fading_corr_eve_twostage/`) and the stability sweep (`logs/stability_sweep/`).

## Key options

| Option | Meaning |
|---|---|
| `wdim` | Alphabet size \|W\| |
| `seed` | Random seed (10 in all experiment configs) |
| `model.acc_weight` | Mismatch weight lambda_1 |
| `model.leak_weight` | Leakage weight lambda_2 scale |
| `model.adaptive_leak_weight` | Adaptive leakage weighting |
| `model.train_eve_per_steps` | Predictor update schedule |
| `model.after_steps_no_ab` | Training step after which the encoder pair is frozen; -1 never |
| `data.correlated_eve` | Eve observes a channel correlated with Alice and Bob |
| `data.noise_db_alice` | Noise level in dB; a two-element range samples uniformly per sample (mixed SNR) |
| `data.num_workers` | Data-loader workers; the fading stream is seeded per worker |
| `data.eve_range_uncertainty`, `data.eve_angle_uncertainty` | Eve position uncertainty Delta D (m) and Delta Theta (deg), RA maps |
| `trainer.max_epochs` | Epochs |
| `trainer.devices` | GPUs, for example `'trainer.devices=[0]'` |
| `logger` | `wandb` or `csv` |

Single run:

```bash
python src/train.py experiment=vpq_fading wdim=64 data.num_workers=16 'trainer.devices=[0]'
```

## Local settings

`configs/local/default.yaml` is loaded after every experiment config and is ignored by git.
Use it for machine-specific paths and for another logger:

```yaml
# @package _global_
defaults:
  - override /logger: csv
paths:
  data_dir: /path/to/data/
  log_dir: /path/to/logs/
```

With another logger, training and evaluation work unchanged.
Fig. 3 and Fig. 4 read the wandb run files and cannot be drawn.

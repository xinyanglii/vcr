# Variational Secret Common Randomness Extraction

Code for the paper [Variational Secret Common Randomness Extraction](https://arxiv.org/abs/2510.02048) (IEEE Transactions on Wireless Communications, vol. 25, pp. 26256–26271, 2026, [doi:10.1109/TWC.2026.3748525](https://doi.org/10.1109/TWC.2026.3748525)).
Stage 1 (VPQ, variational probabilistic quantization) trains neural encoders that map the correlated observations of Alice and Bob to discrete symbols W and V, with a mismatch loss, a uniformity loss and, against an eavesdropper Eve, a leakage loss estimated by an adversarially trained predictor.
Stage 2 reconciles the residual mismatches with a Reed-Solomon code-offset secure sketch.

The repository reproduces the fading-channel results of Sec. III-D (Figs. 3-7, Tables I-III) and the synthesized RA-map results of Sec. IV (Fig. 8(a), Table IV, the reconciliation numbers of Sec. IV-C and Remark 5).

## Installation

Reference environment: Linux, Python 3.10.16, PyTorch 2.7.1 with CUDA 12.6, NVIDIA A100-SXM4-80GB.
All Python packages are pinned in `requirements.txt`.
`torch==2.7.1` from PyPI on Linux is the CUDA 12.6 build.

```bash
git clone https://github.com/xinyanglii/vcr.git && cd vcr
conda create -n vcr python=3.10 && conda activate vcr
pip install -r requirements.txt
pip install -e .
```

The figure scripts render text with LaTeX through SciencePlots and need a LaTeX installation (`latex` and `dvipng`).
Generating the RA-map dataset needs MATLAB R2023b or newer with the 5G Toolbox, Communications Toolbox, Phased Array System Toolbox and Statistics and Machine Learning Toolbox; the Parallel Computing Toolbox speeds it up ([docs/data.md](docs/data.md)).

Experiment configs log to Weights & Biases.
Run `wandb login`, or set `WANDB_MODE=offline` to keep the logs local without an account.
All commands run from the repository root.

## Quick start

Run the fast tests (CPU, about 20 s), or all 39 tests (about 8 min; some need a GPU):

```bash
pytest -k "not slow"
pytest
```

Run a one-epoch training smoke test on one GPU (under a minute); it writes to `logs/smoke`:

```bash
python src/train.py experiment=vpq_fading wdim=16 data.num_workers=16 \
    trainer.max_epochs=1 logger=csv hydra.run.dir=logs/smoke
```

The evaluation scripts read the runs of the training recipes below.

## Reproducing the paper

Training recipes are shell scripts; run them as they are.
Evaluation reads the newest `last*.ckpt` of each run and writes to `results/data/` and `results/figs/`.
[docs/reproduce.md](docs/reproduce.md) gives the full procedure, the expected values and the compute budget.

| Artifact | Command | Output |
|---|---|---|
| Training, fading | `bash scripts/train_fading.sh` | `logs/fading_*` |
| Training, baselines | `bash scripts/train_baselines.sh` | `logs/miae_fading`, `logs/daae_fading` |
| Training, stability sweep | `bash scripts/stability_sweep.sh` | `logs/stability_sweep` |
| Training, RA maps | `bash scripts/train_ramap.sh` | `logs/ramap`, `logs/ramap_eve` |
| Fig. 3 | `python scripts/plot_convergence.py` | `results/figs/convergence_fading.pdf` |
| Fig. 4 | `python scripts/stability_map.py`, `python scripts/plot_stability_region.py` | `results/figs/stability_region.pdf` |
| Figs. 5, 6, Table III | `python scripts/eval_fading.py snr --scenario <no_eve\|uncorr_eve\|corr_eve>`, `python scripts/plot_snr_sweep.py` | `results/figs/fading_snr_no_eve.pdf`, `fading_snr_corr_eve.pdf` |
| Fig. 7 | `python scripts/eval_fading.py kmr`, `python scripts/plot_kmr.py` | `results/figs/fading_kmr_snr20dB.pdf` |
| Table I | `python scripts/eval_quantizer_ablation.py` | `results/data/quantizer_ablation.npz` |
| Table II | `python scripts/eval_pa_comparison.py` | `results/data/pa_comparison.npz` |
| Table IV, Sec. IV-C | `python scripts/eval_ramap.py vpq`, `python scripts/eval_ramap.py kmr --sweep` | `results/data/ramap_vpq_metrics.npz`, `ramap_kmr.npz` |
| Table IV intervals (Sec. IV-C) | `python scripts/eval_ramap_ci.py` | `results/data/ramap_ci.npz` |
| Fig. 8(a) | `python scripts/plot_ramap_examples.py` | `results/figs/dm_ramap.pdf` |
| Remark 5 | `python scripts/sync_overhead.py` | printed |

Fading training is deterministic under seed 10 on the reference environment.
Retraining with these scripts reproduces every fading number printed in the paper.
On other GPU models, drivers or library versions, cuDNN and cuBLAS may select different kernels, and the last digits can change.
RA-map training runs 4-GPU DDP with non-deterministic CUDA kernels, so repeated runs differ slightly.
A full retraining of the Table IV models stays within 0.054 of the printed Pr{W=V} ([docs/reproduce.md](docs/reproduce.md#table-iv-and-sec-iv-c-ra-maps)).

## Repository layout

```
configs/   Hydra configs (experiment/ holds one file per training setup)
src/       data modules, models (VPQ, MIAE, DAAE, encoders, RS reconciliation), metrics, train/eval entry points
scripts/   training recipes (*.sh), evaluation and plotting scripts
matlab/    RA-map dataset generation (DeepMIMO + 5G NR)
tests/     pytest suite
docs/      reproduction, data and configuration guides
```

## Citation

```bibtex
@article{li2026variational,
  title   = {Variational Secret Common Randomness Extraction},
  author  = {Li, Xinyang and Andrei, Vlad C. and Gu, Peter J. and Chen, Yiqi and M{\"o}nich, Ullrich J. and Boche, Holger},
  journal = {IEEE Transactions on Wireless Communications},
  volume  = {25},
  pages   = {26256--26271},
  year    = {2026},
  doi     = {10.1109/TWC.2026.3748525},
  note    = {arXiv:2510.02048}
}
```

## License

The code is released under the MIT License ([LICENSE](LICENSE)).
Third-party files keep their own licenses ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); in particular, `matlab/DeepMIMO-5GNR/` is licensed CC BY-NC-SA 4.0.

## Acknowledgements

The training code is built on the [Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template).
The RA-map dataset uses the [DeepMIMO](https://www.deepmimo.net/) O1_28 scenario.

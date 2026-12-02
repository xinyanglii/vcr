# RA-map dataset

The synthesized range-angle (RA) maps come from the DeepMIMO O1_28 ray-tracing scenario with a 5G NR waveform at 28 GHz.
Four steps produce the dataset the training scripts read.
The fading experiments need no data; they generate samples on the fly.

| Step | Output | Size |
|---|---|---|
| 1. Download the scenario | `matlab/DeepMIMO-5GNR/Raytracing_scenarios/O1_28/` | |
| 2. `genchannel` | `matlab/DeepMIMO-5GNR/DeepMIMO_dataset/O1_28/` | |
| 3. `generate_dm_dataset.sh` | `data/O1_28/bs_<b>/ue_<u>.mat` | about 436 GB |
| 4. `preprocess_dataset_dm.py` | `data/O1_28_40m_np/bs_<b>/ue_<u>.npz` | about 67 GB |

## 1. Download the scenario

Download the DeepMIMO O1_28 scenario of the DeepMIMO 5G NR version from <https://www.deepmimo.net/scenarios/o1-scenario/>.
Unpack it to `matlab/DeepMIMO-5GNR/Raytracing_scenarios/O1_28/`.

## 2. Generate the channels

```bash
cd matlab && matlab -batch genchannel
```

This writes `channels_bs_<b>.mat` for the 18 base stations and `dm_params.mat` to `matlab/DeepMIMO-5GNR/DeepMIMO_dataset/O1_28/`.
The users are subsampled as set in `matlab/DeepMIMO-5GNR/parameters.m`: user rows 1-5203, row and user subsampling 0.4, and a per-UE radar cross-section drawn uniformly from [-20, 0] dBsm.
The radar cross-sections are drawn with `unifrnd` (Statistics and Machine Learning Toolbox) inside a `parfor` loop over the base stations, which runs in parallel with the Parallel Computing Toolbox and serially without it.

## 3. Simulate the RA maps

```bash
cd matlab && bash generate_dm_dataset.sh
```

The script starts 18 background MATLAB processes, one per base station, each running `e2esim.m` with `bsindices=<b>`.
Logs go to `matlab/output_<b>.log`.
Existing files are skipped, so an interrupted run resumes.
Running `e2esim.m` directly processes all 18 base stations in one process.

`e2esim.m` sets `rng(10)` at the top.
With `fastGeneration = true` (the default, used for the paper) it probes the channel impulse response directly.
With `fastGeneration = false` it runs the full 5G NR PDSCH transmit-receive chain for every beam, which is slower.

Each `ue_<u>.mat` stores:

- the base-station (Alice) RA map and the UE (Bob) RA map,
- the static-clutter map,
- the range and angle grids,
- the true Bob distance and angle (`b2u_dist`, `b2u_angle`), which place the correlated Eve.

## 4. Crop the maps

```bash
python scripts/preprocess_dataset_dm.py
```

The script crops the maps to 40 m and writes `data/O1_28_40m_np/bs_<b>/ue_<u>.npz`, processing the base-station folders in parallel.
The result is 204,192 files in 18 base-station folders.

## Data location

`scripts/preprocess_dataset_dm.py` and `scripts/plot_ramap_examples.py` read `<repo>/data/` directly.
Training and evaluation read `paths.data_dir`.
If the data lives elsewhere, make `data/` a symlink or set `paths.data_dir` ([configuration.md](configuration.md)).
`scripts/eval_ramap.py` accepts `--data-dir` to replace the data directory stored in the checkpoints.

## Training samples

Training samples half of the users of every base station (`ue_downsample_factor` 0.5, fixed seed), which gives 102,090 samples.
They are split 80/10/10 with a fixed seed; the test split has 10,209 samples.
The models add receiver noise drawn per sample, with the noise power uniform in [-160, -120] dB.

## Regeneration

Regenerating the dataset with MATLAB produces a new random realization.
The per-UE radar cross-sections are drawn inside the `parfor` loop of `genchannel.m`, and `rng(10)` does not seed the streams of the parallel workers.
The examples of Fig. 8(a) and the Table IV values depend on the realization.

## Third-party code and citation

The DeepMIMO-5GNR code under `matlab/DeepMIMO-5GNR/` is third-party, licensed CC BY-NC-SA 4.0, and modified as listed in `matlab/DeepMIMO-5GNR/README.md`.
When using the dataset, cite DeepMIMO (A. Alkhateeb, "DeepMIMO: A Generic Deep Learning Dataset for Millimeter Wave and Massive MIMO Applications," ITA 2019) and Remcom Wireless InSite.

"""
Fig. 3: VPQ training dynamics on the fading channel.

Reads the local wandb run files that training writes (online or offline mode)
from the run directories under logs/.

Output under results/figs/:
  convergence_fading.pdf   H(W), Pr{W=V} and the VUB-VLB gap over epochs, 3 scenarios
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from matplotlib import cm
from matplotlib.lines import Line2D
from stability_map import load_history

plt.style.use(["science", "ieee"])
plt.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{bm,amsmath,amsfonts}",
        "font.serif": "Times New Roman",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.4,
        "axes.linewidth": 0.7,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
SAVE_DIR = os.path.join(PROJECT_ROOT, "results", "figs")

WDIMS = [16, 32, 64, 128, 256]
SETTINGS = ["no_eve", "eve_uncorr", "eve_corr"]
SETTING_LABELS = {"no_eve": "No Eve", "eve_uncorr": "Uncorr. Eve", "eve_corr": "Corr. Eve"}

# Match plot_snr_sweep.py palette: viridis sequential (dark = large W)
_viridis = cm.get_cmap("viridis")(np.linspace(0.85, 0.15, len(WDIMS)))
WDIM_COLORS = {w: _viridis[i] for i, w in enumerate(WDIMS)}

LOG_SUBDIR_TEMPLATE = {
    "no_eve": "fading_no_eve/D8/W{wdim}",
    "eve_uncorr": "fading_with_eve/D8/correlated_eve=False/W{wdim}",
    "eve_corr": "fading_corr_eve_twostage/ft_W{wdim}",
}

LINE_KWARGS = dict(linewidth=0.9, alpha=0.95)


def discover_run_dir(log_dir, setting, wdim):
    run_dir = os.path.join(log_dir, LOG_SUBDIR_TEMPLATE[setting].format(wdim=wdim))
    if glob.glob(os.path.join(run_dir, "wandb", "*run-*", "*.wandb")):
        return run_dir
    return None


def discover_all_runs(log_dir):
    runs = {}
    for wdim in WDIMS:
        runs[wdim] = {}
        for setting in SETTINGS:
            run_dir = discover_run_dir(log_dir, setting, wdim)
            if run_dir:
                runs[wdim][setting] = run_dir
            else:
                print(f"  [warn] no local wandb dir for {setting} W={wdim}")
    return runs


def fetch_epoch_data(run_dir):
    rows = load_history(
        run_dir,
        keys=[
            "epoch",
            "train/Ha_epoch",
            "train/acc_epoch",
            "train/mi_vlb_epoch",
            "train/mi_vub_epoch",
        ],
    )
    return pd.DataFrame(rows or [])


def fetch_all(runs):
    data = {}
    for wdim in WDIMS:
        data[wdim] = {}
        for setting in SETTINGS:
            if setting not in runs.get(wdim, {}):
                continue
            df = fetch_epoch_data(runs[wdim][setting])
            data[wdim][setting] = df
            print(f"  wdim={wdim:>3}, {setting:<12}: {len(df)} epochs")
    return data


def smooth(y, window=5):
    if len(y) < window:
        return y
    s = pd.Series(y).rolling(window, center=True, min_periods=1).mean()
    return s.values


def plot_convergence_all(data, filename):
    """3 rows x 3 cols: rows = H(W), Pr{W=V}, VUB-VLB gap; cols = 3 Eve scenarios.

    The no-Eve column of the leakage-gap row is left empty because I(W;Z) is
    trivially zero by data processing and the VLB/VUB estimators are not run.
    """
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 3.8), sharex="col")

    for j, setting in enumerate(SETTINGS):
        ax_top = axes[0, j]
        ax_mid = axes[1, j]
        ax_bot = axes[2, j]

        for wdim in WDIMS:
            if setting not in data[wdim]:
                continue
            df = data[wdim][setting]
            epochs = df["epoch"].values
            ha = df["train/Ha_epoch"].values
            acc = df["train/acc_epoch"].values
            color = WDIM_COLORS[wdim]

            ax_top.plot(epochs, smooth(ha), color=color, **LINE_KWARGS)
            ax_mid.plot(epochs, smooth(acc), color=color, **LINE_KWARGS)

            if setting != "no_eve":
                vlb = df["train/mi_vlb_epoch"].values
                vub = df["train/mi_vub_epoch"].values
                gap = vub - vlb
                ax_bot.plot(epochs, smooth(gap), color=color, **LINE_KWARGS)

        for wdim in WDIMS:
            ax_top.axhline(
                np.log2(wdim),
                color=WDIM_COLORS[wdim],
                linestyle=":",
                linewidth=0.6,
                alpha=0.5,
            )
            if setting != "no_eve":
                ax_bot.axhline(
                    np.log2(wdim),
                    color=WDIM_COLORS[wdim],
                    linestyle=":",
                    linewidth=0.6,
                    alpha=0.5,
                )

        ax_top.set_title(SETTING_LABELS[setting], fontsize=9, pad=3)
        ax_top.set_ylim(3.5, 8.3)
        ax_mid.set_ylim(0.05, 0.75)
        if setting != "no_eve":
            ax_bot.set_ylim(3.5, 9.0)
        else:
            ax_bot.set_axis_off()
        ax_bot.set_xlabel("Epoch")
        for ax in (ax_top, ax_mid, ax_bot):
            ax.tick_params(which="both", direction="in", top=True, right=True)

    axes[0, 0].set_ylabel("$H(W)$ (bits)")
    axes[1, 0].set_ylabel(r"$\Pr\{W=V\}$")
    axes[2, 1].set_ylabel(r"$\mathcal{I}_{\mathrm{VUB}} - \mathcal{I}_{\mathrm{VLB}}$ (bits)")

    # Put the legend inside the empty No-Eve gap cell (bottom-left).
    handles = [Line2D([0], [0], color=WDIM_COLORS[w], linewidth=1.2) for w in WDIMS]
    labels = [f"$|\\mathcal{{W}}|={w}$" for w in WDIMS]
    axes[2, 0].legend(
        handles,
        labels,
        loc="center",
        ncol=1,
        fontsize=9,
        frameon=True,
        framealpha=0.95,
        edgecolor="0.6",
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.985,
        top=0.95,
        bottom=0.08,
        wspace=0.22,
        hspace=0.15,
    )

    path = os.path.join(SAVE_DIR, filename)
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default=LOG_DIR, help="Training log root (default: <project>/logs)")
    args = ap.parse_args()

    print("Discovering local wandb runs...")
    runs = discover_all_runs(os.path.abspath(args.log_dir))
    found = sum(len(s) for s in runs.values())
    print(f"  found {found} runs")
    if found == 0:
        print("  No local training output found. Run training first.")
        return

    print("\nReading metrics from the local wandb files...")
    data = fetch_all(runs)

    print("\nPlotting convergence...")
    os.makedirs(SAVE_DIR, exist_ok=True)
    plot_convergence_all(data, "convergence_fading.pdf")


if __name__ == "__main__":
    main()

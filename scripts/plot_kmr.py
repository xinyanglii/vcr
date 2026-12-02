"""
KMR (Key Mismatch Rate) curves for the fading-channel case study.

Shows reconciliation reliability vs target key rate for all VPQ alphabets
W in {16,32,64,128,256} at SNR_ab=20 dB across the three Eve scenarios.
The theoretical universal benchmark R*_univ = (1 - h_q(p_e)) log q from
Theorem 2 is marked as a vertical line per alphabet.

Fig. 7. Output:
  results/figs/fading_kmr_snr20dB.pdf
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from matplotlib import cm
from matplotlib.lines import Line2D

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
    }
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "results", "data")
SNR_SWEEP_DIR = DATA_DIR
SAVE_DIR = os.path.join(PROJECT_ROOT, "results", "figs")
os.makedirs(SAVE_DIR, exist_ok=True)

VPQ_W = [16, 32, 64, 128, 256]
_viridis = cm.get_cmap("viridis")(np.linspace(0.85, 0.15, len(VPQ_W)))
VPQ_COLORS = {w: _viridis[i] for i, w in enumerate(VPQ_W)}
VPQ_MARKERS = {16: "o", 32: "s", 64: "^", 128: "D", 256: "v"}

SCENARIOS = ["no_eve", "uncorr_eve", "corr_eve"]
SCENARIO_LABELS = {
    "no_eve": "(a) No Eve",
    "uncorr_eve": "(b) Uncorrelated Eve",
    "corr_eve": "(c) Correlated Eve",
}

LINE_KWARGS = dict(linewidth=1.15, markersize=4.0, markeredgewidth=0.5)


def load_kmr():
    path = os.path.join(DATA_DIR, "fading_kmr_snr20dB.npz")
    d = np.load(path, allow_pickle=True)
    return d["kmr"].item(), np.array(d["target_key_rate"], dtype=float), float(d["test_snr"])


def load_r_univ(test_snr=20.0):
    """Read R*_univ per W per scenario at the given test SNR."""
    r_univ = {}
    for scen in SCENARIOS:
        d = np.load(os.path.join(DATA_DIR, f"fading_snr_sweep_{scen}.npz"), allow_pickle=True)
        data = d["data"].item()
        r_univ[scen] = {}
        for w in VPQ_W:
            entry = data[f"VPQ W={w}"][float(test_snr)]
            r_univ[scen][w] = float(entry["R_univ"])
    return r_univ


def _draw_panel(ax, kmr_scenario, target_rates, r_univ, title):
    # KMR curves for each W
    for w in VPQ_W:
        if w not in kmr_scenario:
            continue
        y = np.array(kmr_scenario[w], dtype=float)
        ax.plot(
            target_rates,
            y,
            color=VPQ_COLORS[w],
            marker=VPQ_MARKERS[w],
            label=f"$|\\mathcal{{W}}|={w}$",
            **LINE_KWARGS,
        )

    # Theoretical benchmark R*_univ as a triangle marker on the x-axis
    for w in VPQ_W:
        if w in r_univ:
            ax.plot(
                r_univ[w],
                -0.01,
                marker=7,  # caretdown pointing up from x-axis
                color=VPQ_COLORS[w],
                markersize=6,
                markeredgewidth=0.8,
                clip_on=False,
                zorder=5,
            )

    ax.set_xlabel(r"Target key rate (bits/symbol)")
    ax.set_ylabel(r"KMR $\Pr\{K\neq L\}$")
    ax.set_title(title, fontsize=8, pad=3)
    ax.set_ylim(-0.03, 1.05)
    xmax = max(max(r_univ.values()) + 0.3, 4.5)
    ax.set_xlim(left=0.5, right=xmax)
    ax.set_xticks(list(range(1, int(xmax) + 1)))
    ax.tick_params(which="both", direction="in", top=True, right=True)


def fig_kmr():
    kmr, target_rates, test_snr = load_kmr()
    r_univ = load_r_univ(test_snr=test_snr)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), constrained_layout=False)
    for ax, scen in zip(axes, SCENARIOS):
        _draw_panel(ax, kmr[scen], target_rates, r_univ[scen], SCENARIO_LABELS[scen])

    # Shared legend: W colors + one entry for the R*_univ tick
    handles = [
        Line2D(
            [0],
            [0],
            color=VPQ_COLORS[w],
            marker=VPQ_MARKERS[w],
            **LINE_KWARGS,
        )
        for w in VPQ_W
    ]
    labels = [f"$|\\mathcal{{W}}|={w}$" for w in VPQ_W]
    handles.append(
        Line2D(
            [0],
            [0],
            color="gray",
            marker=7,
            markersize=6,
            linestyle="None",
            markeredgewidth=0.8,
        )
    )
    labels.append(r"$R_{\mathrm{univ}}^{\star}$ (Thm.\,2)")

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=6,
        fontsize=7,
        columnspacing=1.4,
        frameon=True,
        framealpha=0.95,
        edgecolor="0.6",
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.90, bottom=0.27, wspace=0.35)

    out = os.path.join(SAVE_DIR, "fading_kmr_snr20dB.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  wrote {out}")


if __name__ == "__main__":
    fig_kmr()

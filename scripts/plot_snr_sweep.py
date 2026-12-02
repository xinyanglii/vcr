"""
SNR sweep figures for the fading-channel case study (Sec. III-D).

Output under results/figs/:
  fading_snr_no_eve.pdf     Fig. 5: I(W;V) vs SNR (no Eve)
  fading_snr_corr_eve.pdf   Fig. 6: C_SK and I(W;Z) vs SNR (correlated Eve)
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
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "0.6",
        "legend.borderpad": 0.35,
        "legend.labelspacing": 0.3,
        "legend.handletextpad": 0.5,
        "legend.handlelength": 2.2,
    }
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "results", "data")
SAVE_DIR = os.path.join(PROJECT_ROOT, "results", "figs")
os.makedirs(SAVE_DIR, exist_ok=True)

# Sequential palette for VPQ (dark = large W), sampled from viridis
# Restricted to mid-range for good contrast on white background
VPQ_W = [16, 32, 64, 128, 256]
_viridis_samples = cm.get_cmap("viridis")(np.linspace(0.85, 0.15, len(VPQ_W)))
VPQ_COLORS = {w: _viridis_samples[i] for i, w in enumerate(VPQ_W)}
VPQ_MARKERS = {16: "o", 32: "s", 64: "^", 128: "D", 256: "v"}

BASELINE_STYLES = {
    "Conv. KG (b=1)": dict(color="#c0392b", linestyle="--", marker="X", label="Conv. KG"),
    "MIAE (M=8)": dict(color="#4a4a4a", linestyle="-.", marker="P", label="MIAE"),
    "DAAE (M=8)": dict(color="#7f7f7f", linestyle=":", marker="*", label="DAAE"),
}

VPQ_KEYS = [f"VPQ W={w}" for w in VPQ_W]
BASELINE_KEYS = list(BASELINE_STYLES.keys())

LINE_KWARGS = dict(linewidth=1.15, markersize=4.0, markeredgewidth=0.5)


def load_sweep(scenario):
    path = os.path.join(DATA_DIR, f"fading_snr_sweep_{scenario}.npz")
    d = np.load(path, allow_pickle=True)
    return d["data"].item(), np.array(d["snr_ab_list"], dtype=float)


def _extract(data, method, snrs, key):
    return np.array([data[method][float(s)].get(key, np.nan) for s in snrs])


def _draw_curves(ax, data, snrs, metric):
    for w in VPQ_W:
        k = f"VPQ W={w}"
        y = _extract(data, k, snrs, metric)
        ax.plot(
            snrs,
            y,
            color=VPQ_COLORS[w],
            marker=VPQ_MARKERS[w],
            label=f"VPQ $|\\mathcal{{W}}|={w}$",
            **LINE_KWARGS,
        )
    for k in BASELINE_KEYS:
        y = _extract(data, k, snrs, metric)
        s = BASELINE_STYLES[k]
        ax.plot(
            snrs,
            y,
            color=s["color"],
            linestyle=s["linestyle"],
            marker=s["marker"],
            label=s["label"],
            **LINE_KWARGS,
        )


def _style_ax(ax, ylabel):
    ax.set_xlabel(r"SNR$_{\mathrm{ab}}$ (dB)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.tick_params(which="both", direction="in", top=True, right=True)


def _shared_legend_handles():
    """Reusable handles so subfigures can share one legend block."""
    handles = []
    labels = []
    for w in VPQ_W:
        handles.append(
            Line2D(
                [0],
                [0],
                color=VPQ_COLORS[w],
                marker=VPQ_MARKERS[w],
                **LINE_KWARGS,
            )
        )
        labels.append(f"VPQ $|\\mathcal{{W}}|={w}$")
    for k in BASELINE_KEYS:
        s = BASELINE_STYLES[k]
        handles.append(
            Line2D(
                [0],
                [0],
                color=s["color"],
                linestyle=s["linestyle"],
                marker=s["marker"],
                **LINE_KWARGS,
            )
        )
        labels.append(s["label"])
    return handles, labels


# -----------------------------------------------------------------------
# Fig. 5: no_eve I(W;V) vs SNR
# -----------------------------------------------------------------------
def fig_no_eve():
    data, snrs = load_sweep("no_eve")
    # Match IEEEtran columnwidth exactly (see fig_corr_eve for rationale).
    fig, ax = plt.subplots(figsize=(3.487, 2.8), constrained_layout=True)
    _draw_curves(ax, data, snrs, "I_WV")
    _style_ax(ax, r"$I(W;V)$ (bits)")
    ax.set_ylim(bottom=0)

    handles, labels = _shared_legend_handles()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=3,
        fontsize=7,
        columnspacing=0.8,
        handletextpad=0.3,
        frameon=True,
        framealpha=0.95,
        edgecolor="0.6",
    )

    out = os.path.join(SAVE_DIR, "fading_snr_no_eve.pdf")
    import matplotlib as _mpl

    with _mpl.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out)
        fig.savefig(out.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  wrote {out}")


# -----------------------------------------------------------------------
# Fig. 6: corr_eve — C_SK and I(W;Z), shared legend
# -----------------------------------------------------------------------
def fig_corr_eve():
    data, snrs = load_sweep("corr_eve")
    # Stacked single-column layout. No (a)/(b) titles: the two axes share the
    # x-axis and are identified by their ylabels, not by subfigure labels.
    # Match IEEEtran columnwidth (252 pt = 3.487 in) exactly so the PDF
    # natural width equals the LaTeX \columnwidth, avoiding any scaling.
    # Each of the two stacked axes should match the per-panel height of
    # fig_no_eve (figsize height 2.8 in with legend below), so total height
    # is ~2x that of fig_no_eve.
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(3.487, 5.0), sharex=True, constrained_layout=True
    )

    _draw_curves(ax1, data, snrs, "C_SK")
    ax1.set_ylabel(r"$C_{\mathrm{SK}}$ (bits)")
    ax1.set_ylim(bottom=0)

    _draw_curves(ax2, data, snrs, "I_WZ")
    _style_ax(ax2, r"$I(W;Z)$ (bits)")
    ax2.set_ylim(bottom=-0.05)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax1.tick_params(which="both", direction="in", top=True, right=True, labelbottom=False)

    handles, labels = _shared_legend_handles()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=3,
        fontsize=7,
        columnspacing=0.8,
        handletextpad=0.3,
        frameon=True,
        framealpha=0.95,
        edgecolor="0.6",
    )

    out = os.path.join(SAVE_DIR, "fading_snr_corr_eve.pdf")
    # Save with figure bbox (not "tight") so the PDF width equals figsize
    # (3.487 in = \columnwidth). Otherwise a legend that spills past the axes
    # would enlarge the saved bbox and cause the image to overflow the column.
    import matplotlib as _mpl

    with _mpl.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out)
        fig.savefig(out.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"  wrote {out}")


if __name__ == "__main__":
    fig_no_eve()
    fig_corr_eve()

"""Fig. 4: the stability region of the adversarial training.

Reads the verdicts produced by `stability_map.py` (results/data/stability_map.npz)
and draws the Axis-A grid: alphabet size against the mismatch weight, one cell per
run, coloured by which part of the equilibrium the run reached.

Output: results/figs/stability_region.pdf
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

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
        "axes.grid": False,
    }
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(PROJECT_ROOT, "results", "data", "stability_map.npz")
SAVE_DIR = os.path.join(PROJECT_ROOT, "results", "figs")

LAMBDAS = [1, 2, 3, 4, 6, 8]
ALPHABETS = [16, 32, 64, 128, 256]

# operating points used in the paper: lambda_1 = 2 for |W| <= 64, 4 for |W| >= 128
OPERATING = {16: 2, 32: 2, 64: 2, 128: 4, 256: 4}

FILL = {
    "ok": "#c3dcf2",
    "entropy-collapse": "#f7d3c0",
    "agreement-collapse": "#ded9ec",
}
HATCH = {"ok": None, "entropy-collapse": "///", "agreement-collapse": "\\\\\\"}
HATCH_COLOR = "0.78"


def load_grid():
    runs = np.load(DATA, allow_pickle=True)["runs"]
    grid = {}
    for r in runs:
        if r["axis"] != "A":
            continue
        lam = int(str(r["knob"]).replace("aw", ""))
        grid[(int(r["W"]), lam)] = r
    missing = [(w, a) for w in ALPHABETS for a in LAMBDAS if (w, a) not in grid]
    if missing:
        raise SystemExit(f"missing runs: {missing}")
    return grid


def main():
    grid = load_grid()
    os.makedirs(SAVE_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.4, 2.25))

    for j, w in enumerate(ALPHABETS):
        for i, lam in enumerate(LAMBDAS):
            r = grid[(w, lam)]
            lab = r["label"]
            ax.add_patch(
                Rectangle(
                    (i, j),
                    1,
                    1,
                    facecolor=FILL[lab],
                    edgecolor=HATCH_COLOR,
                    linewidth=0.35,
                    hatch=HATCH[lab],
                )
            )
            ax.text(
                i + 0.5,
                j + 0.5,
                f"{r['csk']:.2f}",
                ha="center",
                va="center",
                fontsize=5.2,
                color="0.15",
                zorder=4,
            )

    # the band, as one staircase outline
    for j, w in enumerate(ALPHABETS):
        ok = [i for i, lam in enumerate(LAMBDAS) if grid[(w, lam)]["label"] == "ok"]
        lo, hi = min(ok), max(ok) + 1
        ax.add_patch(
            Rectangle((lo, j), hi - lo, 1, facecolor="none", edgecolor="k", linewidth=1.3)
        )

    for j, w in enumerate(ALPHABETS):
        i = LAMBDAS.index(OPERATING[w])
        ax.plot(
            i + 0.18,
            j + 0.78,
            marker="*",
            markersize=6,
            markerfacecolor="w",
            markeredgecolor="k",
            markeredgewidth=0.7,
            linestyle="none",
            zorder=5,
        )

    ax.set_xlim(0, len(LAMBDAS))
    ax.set_ylim(0, len(ALPHABETS))
    ax.set_xticks(np.arange(len(LAMBDAS)) + 0.5)
    ax.set_xticklabels([str(v) for v in LAMBDAS])
    ax.set_yticks(np.arange(len(ALPHABETS)) + 0.5)
    ax.set_yticklabels([str(v) for v in ALPHABETS])
    ax.set_xlabel(r"mismatch weight $\lambda_1$")
    ax.set_ylabel(r"$|\mathcal{W}|$")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_linewidth(0.7)

    handles = [
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor=FILL["agreement-collapse"],
            edgecolor=HATCH_COLOR,
            linewidth=0.35,
            hatch=HATCH["agreement-collapse"],
        ),
        Rectangle((0, 0), 1, 1, facecolor=FILL["ok"], edgecolor="k", linewidth=1.1),
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor=FILL["entropy-collapse"],
            edgecolor=HATCH_COLOR,
            linewidth=0.35,
            hatch=HATCH["entropy-collapse"],
        ),
        Line2D(
            [],
            [],
            marker="*",
            markersize=7,
            markerfacecolor="w",
            markeredgecolor="k",
            markeredgewidth=0.7,
            linestyle="none",
        ),
    ]
    ax.legend(
        handles,
        [r"$I(W;V)=0$", r"$C_{\mathrm{SK}}>0$", r"$H(W)=0$", "operating point"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=4,
        fontsize=5.5,
        frameon=False,
        handlelength=1.3,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    out = os.path.join(SAVE_DIR, "stability_region.pdf")
    fig.savefig(out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()

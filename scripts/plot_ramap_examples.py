"""Render results/figs/dm_ramap.pdf, the synthesized RA-map examples of Fig. 8(a).

L.seed_everything(28) fixes which samples are drawn.
"""

import os
import os.path as osp
from pathlib import Path

import autoroot  # noqa: F401
import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from matplotlib import cm

from src.data.components.ramap_datasets import RAMAPDataset

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", osp.abspath(osp.join(osp.dirname(__file__), "..")))
OUT_DIR = osp.join(PROJECT_ROOT, "results", "figs")

plt.style.use(["science", "ieee"])
plt.rcParams.update(
    {
        "font.serif": "Times New Roman",
        "figure.dpi": 300,
        # Width matches the subfigure slot (0.32 * \textwidth ~ 2.14 in) so no
        # LaTeX scaling is applied; the 3.0 in height keeps the 2x2 RA-map
        # grid inside each panel tall.
        "figure.figsize": (2.14, 3.0),
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{bm,amsmath,amsfonts}",
    }
)

L.seed_everything(28, workers=True)

ds = RAMAPDataset(
    data_dir=Path(PROJECT_ROOT) / "data" / "O1_28_40m_np",
    bs_noise_powerdb_range=(-160, -120),
    ue_noise_powerdb_range=(-160, -120),
    ue_downsample_factor=1.0,
)
filename = "dm_ramap.pdf"

num_data = len(ds)
num_data_plot = 2
indices = np.random.choice(num_data, num_data_plot, replace=False)
print(f"{filename}: indices={indices}")

fig, axes = plt.subplots(2, num_data_plot, sharex=True, sharey=True)
for i, idx in enumerate(indices):
    data_dict = ds[idx]
    axes[0][i].imshow(
        data_dict["xa"],
        cmap=cm.coolwarm,
        extent=[
            ds.bs_angle_grid.min(),
            ds.bs_angle_grid.max(),
            ds.bs_range_grid.min(),
            ds.bs_range_grid.max(),
        ],
        aspect="auto",
        origin="lower",
    )
    axes[1][i].imshow(
        data_dict["xb"],
        cmap=cm.coolwarm,
        extent=[
            ds.ue_angle_grid.min(),
            ds.ue_angle_grid.max(),
            ds.ue_range_grid.min(),
            ds.ue_range_grid.max(),
        ],
        aspect="auto",
        origin="lower",
    )

axes[1][0].set_xlabel("Angle (deg)")
axes[1][0].set_ylabel("Range (m)")
fig.tight_layout()

os.makedirs(OUT_DIR, exist_ok=True)
path = osp.join(OUT_DIR, filename)
fig.savefig(path)
print(f"wrote {path}")
plt.close(fig)

"""Crop the synthesized DeepMIMO RA maps to 40 m.

Reads data/O1_28/bs_*/ue_*.mat written by matlab/e2esim.m, crops the RA maps to
40 m and writes data/O1_28_40m_np/bs_*/ue_*.npz.
"""

import os
from pathlib import Path
from typing import Optional

import numpy as np
import rootutils
from joblib import Parallel, delayed
from scipy.io import loadmat
from tqdm.auto import trange

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
ROOT_DIR = Path(os.environ["PROJECT_ROOT"])
DATA_DIR = ROOT_DIR / "data"

max_range = 40

if max_range >= 88:
    TARGET_DIR = DATA_DIR / "O1_28_np"
else:
    TARGET_DIR = DATA_DIR / f"O1_28_{max_range}m_np"


def main() -> Optional[float]:

    bs_list = os.listdir(DATA_DIR / "O1_28")

    def process_bs(bs: int) -> None:
        bs_dir = DATA_DIR / "O1_28" / bs_list[bs]
        target_dir = TARGET_DIR / bs_list[bs]
        target_dir.mkdir(parents=True, exist_ok=True)
        if not bs_dir.is_dir():
            return
        ue_list = os.listdir(bs_dir)
        for ue in trange(len(ue_list), desc="UE"):
            data_file = bs_dir / ue_list[ue]
            data = dict(loadmat(data_file))
            if data["b2u_dist"] > max_range:
                continue
            else:
                bs_range_grid = data["bs_range_grid"]
                ue_range_grid = data["ue_range_grid"]
                bs_range_ind = np.argmin(np.abs(bs_range_grid - max_range))
                ue_range_ind = np.argmin(np.abs(ue_range_grid - max_range))
                data["bs_ramap"] = data["bs_ramap"][: bs_range_ind + 1]
                data["sc_ramap"] = data["sc_ramap"][: bs_range_ind + 1]
                data["ue_ramap"] = data["ue_ramap"][: ue_range_ind + 1]
                data["bs_range_grid"] = bs_range_grid[:, : bs_range_ind + 1]
                data["ue_range_grid"] = ue_range_grid[:, : ue_range_ind + 1]

            path_to_save = target_dir / ue_list[ue].split(".")[0]
            np.savez(path_to_save, **data)

    num_jobs = os.cpu_count()

    Parallel(n_jobs=num_jobs)(delayed(process_bs)(bs) for bs in range(len(bs_list)))


if __name__ == "__main__":
    main()

import os
import os.path as osp
import random
import re
from pathlib import Path

import autoroot
import numpy as np
from torch.utils.data import Dataset

prjroot = os.environ["PROJECT_ROOT"]

BASE_DATA_DIR = osp.join(prjroot, "data")


def generate_noise(shape: tuple, noise_powerdb: float) -> np.ndarray:
    noise = (np.random.randn(*shape) + 1j * np.random.randn(*shape)) / np.sqrt(2)
    noise *= 10 ** (noise_powerdb / 20)
    return noise


class NormalizeTransform:
    def __init__(self, mean: float, std: float):
        self.mean = mean
        self.std = std

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


class RAMAPDataset(Dataset):
    def __init__(
        self,
        data_dir: str = osp.join(BASE_DATA_DIR, "O1_28_40m_np"),
        data_regex: str | list[str] | None = None,
        ue_downsample_factor: float = 0.5,
        bs_noise_powerdb_range: tuple = (-10, 20),
        ue_noise_powerdb_range: tuple = (-10, 20),
        correlated_eve: bool = False,
        eve_range_uncertainty: float = 3.0,
        eve_angle_uncertainty: float = 10.0,
        alice_transform=None,
        bob_transform=None,
        eve_transform=None,
    ):

        super().__init__()

        data_dir = Path(data_dir)
        self.data_dir = data_dir
        bs_list = sorted(os.listdir(self.data_dir))

        self.data_file_list = []
        rng = np.random.default_rng(42)  # ensure sampling the same indices across workers
        for bs in bs_list:
            bs_dir = osp.join(self.data_dir, bs)
            if not osp.isdir(bs_dir):
                continue
            ue_list = sorted(os.listdir(bs_dir))
            num_users = len(ue_list)
            if ue_downsample_factor < 1.0:
                num_users_selected = int(num_users * ue_downsample_factor)
                if num_users_selected < 1:
                    num_users_selected = 1
                ue_list = rng.choice(ue_list, num_users_selected, replace=False).tolist()
            ue_list.sort()
            self.data_file_list.extend([osp.join(bs_dir, ue) for ue in ue_list])

        self.correlated_eve = correlated_eve
        self.eve_range_uncertainty = eve_range_uncertainty
        self.eve_angle_uncertainty = eve_angle_uncertainty
        self.alice_transform = alice_transform
        self.bob_transform = bob_transform
        self.eve_transform = eve_transform

        self.bs_range_grid = None
        self.bs_angle_grid = None
        self.ue_range_grid = None
        self.ue_angle_grid = None

        self.bs_noise_powerdb_range = bs_noise_powerdb_range
        self.ue_noise_powerdb_range = ue_noise_powerdb_range

        if data_regex is not None:
            if isinstance(data_regex, str):
                data_regex = [data_regex]
            self.data_file_list = [
                f for f in self.data_file_list if any(re.search(regex, f) for regex in data_regex)
            ]
        if not self.data_file_list:
            raise ValueError(f"no data files under {data_dir} matching {data_regex}")

    def __len__(self):
        return len(self.data_file_list)

    def __getitem__(self, idx):
        data_file = self.data_file_list[idx]

        data = np.load(data_file)
        bs_ramap = data["bs_ramap"]
        ue_ramap = data["ue_ramap"]
        sc_ramap = data["sc_ramap"]

        if self.bs_range_grid is None:
            self.bs_range_grid = data["bs_range_grid"].squeeze()
            self.bs_angle_grid = data["bs_angle_grid"].squeeze()
            self.ue_range_grid = data["ue_range_grid"].squeeze()
            self.ue_angle_grid = data["ue_angle_grid"].squeeze()

        bs_ramap = bs_ramap + generate_noise(
            bs_ramap.shape, random.uniform(*self.bs_noise_powerdb_range)
        )
        sc_ramap = sc_ramap + generate_noise(
            sc_ramap.shape, random.uniform(*self.bs_noise_powerdb_range)
        )
        ue_ramap = ue_ramap + generate_noise(
            ue_ramap.shape, random.uniform(*self.ue_noise_powerdb_range)
        )

        bs_ramap = np.abs(bs_ramap) - np.abs(sc_ramap)
        ue_ramap = np.abs(ue_ramap)

        range_gt = data["b2u_dist"].squeeze()
        angle_gt = data["b2u_angle"].squeeze()

        if not self.correlated_eve:
            dist = np.random.uniform(self.bs_range_grid.min(), self.bs_range_grid.max())
            angle = np.random.uniform(self.bs_angle_grid.min(), self.bs_angle_grid.max())
        else:
            dist = range_gt + np.random.uniform(
                -self.eve_range_uncertainty / 2, self.eve_range_uncertainty / 2
            )
            angle = angle_gt + np.random.uniform(
                -self.eve_angle_uncertainty / 2, self.eve_angle_uncertainty / 2
            )

        dist = (dist - np.mean(self.bs_range_grid)) / np.max(self.bs_range_grid) * 2.0
        angle = (angle - np.mean(self.bs_angle_grid)) / np.max(self.bs_angle_grid) * 2.0
        eve_ramap = np.asarray([dist, angle])

        if self.alice_transform is not None:
            bs_ramap = self.alice_transform(bs_ramap)
        if self.bob_transform is not None:
            ue_ramap = self.bob_transform(ue_ramap)
        if self.eve_transform is not None:
            eve_ramap = self.eve_transform(eve_ramap)

        return {
            "xa": bs_ramap.astype(np.float32),
            "xb": ue_ramap.astype(np.float32),
            "xe": eve_ramap.astype(np.float32),
        }

from typing import Optional, Tuple, Union

import torch
from torch.utils.data import IterableDataset


class FadingDataset(IterableDataset):
    """Synthetic Rayleigh fading channel dataset.

    Supports mixed-SNR training: when noise_db_alice/bob/eve is a 2-element
    tuple (lo, hi), noise power is sampled uniformly from [lo, hi] dB per
    sample. A scalar value fixes the noise power.
    """

    def __init__(
        self,
        channel_dim: int,
        channel_db: float,
        channel_db_eve: float,
        noise_db_alice: Union[float, Tuple[float, float]] = -20.0,
        noise_db_bob: Union[float, Tuple[float, float]] = -20.0,
        noise_db_eve: Union[float, Tuple[float, float]] = -10.0,
        correlated_eve: bool = False,
        seed: int = 42,
        stage: str = "train",
    ):
        super().__init__()
        self.channel_dim = channel_dim
        self.channel_db = channel_db
        self.channel_db_eve = channel_db_eve
        self.noise_db_alice = noise_db_alice
        self.noise_db_bob = noise_db_bob
        self.noise_db_eve = noise_db_eve
        self.correlated_eve = correlated_eve

        self.seed = seed
        self._seed0 = seed
        self.stage = stage

    def get_generator(self, worker_info):
        # Distinguish generator seed based on role and worker
        if worker_info is None:
            seed = self.seed
        else:
            seed = self.seed + worker_info.id
        g = torch.Generator()
        g.manual_seed(seed)
        return g

    @staticmethod
    def _sample_noise_db(noise_db, generator):
        """Return noise power in dB, sampling uniformly if noise_db is a range."""
        try:
            # Scalar: fixed noise power
            return float(noise_db)
        except (TypeError, ValueError):
            # Sequence (list, tuple, ListConfig): sample from [lo, hi]
            lo, hi = float(noise_db[0]), float(noise_db[1])
            return lo + (hi - lo) * torch.rand(1, generator=generator).item()

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        assert self.seed - self._seed0 < 20000, (
            f"seed advanced from {self._seed0} to {self.seed}, into the next role's "
            f"window: the train/val/test streams draw from base seeds spaced 20000 "
            f"apart (FadingDataModule), so num_workers x epochs must stay below "
            f"20000 — lower num_workers or widen the role base seeds"
        )
        generator = self.get_generator(worker_info)
        self.seed += worker_info.num_workers if worker_info else 1
        while True:
            channel = torch.randn(self.channel_dim, generator=generator) * 10 ** (
                self.channel_db / 20
            )
            if self.correlated_eve:
                channel_eve = channel
            else:
                channel_eve = torch.randn(self.channel_dim, generator=generator) * 10 ** (
                    self.channel_db_eve / 20
                )

            ndb_a = self._sample_noise_db(self.noise_db_alice, generator)
            ndb_b = self._sample_noise_db(self.noise_db_bob, generator)
            ndb_e = self._sample_noise_db(self.noise_db_eve, generator)

            noise_alice = torch.randn(self.channel_dim, generator=generator) * 10 ** (ndb_a / 20)
            noise_bob = torch.randn(self.channel_dim, generator=generator) * 10 ** (ndb_b / 20)
            noise_eve = torch.randn(self.channel_dim, generator=generator) * 10 ** (ndb_e / 20)

            channel_alice = channel + noise_alice
            channel_bob = channel + noise_bob
            channel_eve = channel_eve + noise_eve

            yield {
                "xa": channel_alice,
                "xb": channel_bob,
                "xe": channel_eve,
            }

    def __len__(self):
        if self.stage == "train":
            return 409600
        elif self.stage == "val":
            return 81920
        elif self.stage == "test":
            return 81920
        raise ValueError(f"unknown stage {self.stage!r}")

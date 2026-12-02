import os
import os.path as osp
from typing import Any, Dict, Optional

import autoroot
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, random_split

from src.data.components.ramap_datasets import RAMAPDataset

prjroot = os.environ["PROJECT_ROOT"]

BASE_DATA_DIR = osp.join(prjroot, "data")


class RAMAPDataModule(LightningDataModule):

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
        train_val_test_split: tuple[float, float, float] = (0.8, 0.1, 0.1),
        alice_transform=None,
        bob_transform=None,
        eve_transform=None,
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
    ) -> None:
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.batch_size_per_device = batch_size

    def setup(self, stage: Optional[str] = None) -> None:
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by Lightning before `trainer.fit()`, `trainer.validate()`, `trainer.test()`, and
        `trainer.predict()`, so be careful not to execute things like random split twice! Also, it is called after
        `self.prepare_data()` and there is a barrier in between which ensures that all the processes proceed to
        `self.setup()` once the data is prepared and available for use.

        :param stage: The stage to setup. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`. Defaults to ``None``.
        """
        # Divide batch size by the number of devices.
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        # load and split datasets only if not loaded already
        if self.data_train is None and self.data_val is None and self.data_test is None:
            self.dataset = RAMAPDataset(
                data_dir=self.hparams.data_dir,
                data_regex=self.hparams.data_regex,
                ue_downsample_factor=self.hparams.ue_downsample_factor,
                bs_noise_powerdb_range=self.hparams.bs_noise_powerdb_range,
                ue_noise_powerdb_range=self.hparams.ue_noise_powerdb_range,
                correlated_eve=self.hparams.correlated_eve,
                eve_range_uncertainty=self.hparams.eve_range_uncertainty,
                eve_angle_uncertainty=self.hparams.eve_angle_uncertainty,
                alice_transform=self.hparams.alice_transform,
                bob_transform=self.hparams.bob_transform,
                eve_transform=self.hparams.eve_transform,
            )
            self.data_train, self.data_val, self.data_test = random_split(
                dataset=self.dataset,
                lengths=self.hparams.train_val_test_split,
                generator=torch.Generator().manual_seed(42),
            )

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the train dataloader.

        :return: The train dataloader.
        """
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            persistent_workers=self.hparams.persistent_workers and self.hparams.num_workers > 0,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        return DataLoader(
            dataset=self.data_val,
            batch_size=min(self.batch_size_per_device, len(self.data_val)),
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            persistent_workers=self.hparams.persistent_workers and self.hparams.num_workers > 0,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        return DataLoader(
            dataset=self.data_test,
            batch_size=min(self.batch_size_per_device, len(self.data_test)),
            # Eval determinism relies on main-process data loading: the dataset
            # draws its noise and Eve position from global RNGs, which worker
            # processes would reseed per run.
            num_workers=0,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            drop_last=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Lightning hook for cleaning up after `trainer.fit()`, `trainer.validate()`,
        `trainer.test()`, and `trainer.predict()`.

        :param stage: The stage being torn down. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
            Defaults to ``None``.
        """
        pass

    def state_dict(self) -> Dict[Any, Any]:
        """Called when saving a checkpoint. Implement to generate and save the datamodule state.

        :return: A dictionary containing the datamodule state that you want to save.
        """
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Called when loading a checkpoint. Implement to reload datamodule state given datamodule
        `state_dict()`.

        :param state_dict: The datamodule state returned by `self.state_dict()`.
        """
        pass

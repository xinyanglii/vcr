from typing import Any, Dict, Optional

from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from src.data.components.fading_datasets import FadingDataset


class FadingDataModule(LightningDataModule):
    def __init__(
        self,
        channel_dim: int = 16,
        channel_db: float = 0.0,
        channel_db_eve: float = 0.0,
        noise_db_alice: float = -20.0,
        noise_db_bob: float = -20.0,
        noise_db_eve: float = -10.0,
        correlated_eve: bool = False,
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        self.batch_size_per_device = batch_size

    def setup(self, stage: Optional[str] = None) -> None:
        self.data_train = FadingDataset(
            channel_dim=self.hparams.channel_dim,
            channel_db=self.hparams.channel_db,
            channel_db_eve=self.hparams.channel_db_eve,
            noise_db_alice=self.hparams.noise_db_alice,
            noise_db_bob=self.hparams.noise_db_bob,
            noise_db_eve=self.hparams.noise_db_eve,
            correlated_eve=self.hparams.correlated_eve,
            seed=0,
            stage="train",
        )
        self.data_val = FadingDataset(
            channel_dim=self.hparams.channel_dim,
            channel_db=self.hparams.channel_db,
            channel_db_eve=self.hparams.channel_db_eve,
            noise_db_alice=self.hparams.noise_db_alice,
            noise_db_bob=self.hparams.noise_db_bob,
            noise_db_eve=self.hparams.noise_db_eve,
            correlated_eve=self.hparams.correlated_eve,
            seed=20000,
            stage="val",
        )
        self.data_test = FadingDataset(
            channel_dim=self.hparams.channel_dim,
            channel_db=self.hparams.channel_db,
            channel_db_eve=self.hparams.channel_db_eve,
            noise_db_alice=self.hparams.noise_db_alice,
            noise_db_bob=self.hparams.noise_db_bob,
            noise_db_eve=self.hparams.noise_db_eve,
            correlated_eve=self.hparams.correlated_eve,
            seed=30000,
            stage="test",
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
            # The streaming dataset advances its RNG state across epochs, so a
            # worker must persist for the stream to continue rather than restart.
            # With num_workers=0 the dataset lives in the main process, which
            # persists anyway (and persistent_workers=True would be rejected).
            persistent_workers=self.hparams.num_workers > 0,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.num_workers > 0,
            drop_last=True,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=self.hparams.num_workers > 0,
            drop_last=True,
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

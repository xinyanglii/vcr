import itertools

import numpy as np
import pytest
import torch

from src.data.components.fading_datasets import FadingDataset
from src.data.fading_datamodule import FadingDataModule


@pytest.mark.parametrize("batch_size", [32, 128])
def test_fading_datamodule(batch_size: int) -> None:
    """The synthetic fading stream yields (xa, xb, xe) batches of the right
    shape and dtype, and the declared epoch length matches the dataset."""
    dm = FadingDataModule(channel_dim=8, batch_size=batch_size, num_workers=0)
    dm.setup()
    assert dm.data_train and dm.data_val and dm.data_test
    assert len(dm.data_train) == 409_600  # one epoch, stated in the paper

    batch = next(iter(dm.train_dataloader()))
    for key in ("xa", "xb", "xe"):
        assert batch[key].shape == (batch_size, 8)
        assert batch[key].dtype == torch.float32


def test_fading_mixed_snr_range() -> None:
    """A (lo, hi) noise range draws per-sample noise powers, so sample-wise
    residual variance varies; a scalar setting keeps it fixed."""
    dm = FadingDataModule(
        channel_dim=64, noise_db_alice=(-30.0, 0.0), noise_db_bob=(-30.0, 0.0), batch_size=256
    )
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    noise = (batch["xa"] - batch["xb"]).var(dim=1)  # 2x noise power per sample
    spread = noise.max() / noise.min()
    assert spread > 10, f"per-sample noise power should span the range, got {spread:.2f}"


def test_fading_correlated_eve_flag() -> None:
    """With correlated_eve=True Eve observes the same channel; without it her
    channel is independent, so her correlation with Alice collapses."""

    def corr(a, b):
        a, b = a.flatten().numpy(), b.flatten().numpy()
        return abs(float(np.corrcoef(a, b)[0, 1]))

    dm = FadingDataModule(channel_dim=64, correlated_eve=True, batch_size=512)
    dm.setup()
    b = next(iter(dm.train_dataloader()))
    assert corr(b["xa"], b["xe"]) > 0.5

    dm = FadingDataModule(channel_dim=64, correlated_eve=False, batch_size=512)
    dm.setup()
    b = next(iter(dm.train_dataloader()))
    assert corr(b["xa"], b["xe"]) < 0.2


def _stream_dataset(seed):
    return FadingDataset(
        channel_dim=4, channel_db=0.0, channel_db_eve=0.0, seed=seed, stage="train"
    )


def test_fading_role_window_guard_fires():
    """Advancing the stream seed past the 20000-wide role window must fail
    fast instead of silently aliasing the next role's stream."""
    ds = _stream_dataset(seed=0)
    ds.seed += 19_999  # what 19,999 single-worker epochs would do: still inside
    next(iter(ds))

    ds = _stream_dataset(seed=0)
    ds.seed += 20_000  # the first advance that crosses into the next role's window
    with pytest.raises(AssertionError, match="role"):
        next(iter(ds))


def test_fading_stream_reproducible_and_epochs_differ():
    """Identically seeded streams agree sample-for-sample; the per-epoch seed
    advance makes epoch 1 a different stream than epoch 0."""
    n = 5

    def take(ds):
        return [s["xa"] for s in itertools.islice(iter(ds), n)]

    a, b = _stream_dataset(seed=0), _stream_dataset(seed=0)
    epoch0_a, epoch0_b = take(a), take(b)
    for x, y in zip(epoch0_a, epoch0_b):
        assert torch.equal(x, y)

    epoch1_a = take(a)  # the first take advanced a.seed by 1, as the loader would
    assert not any(torch.equal(x, y) for x, y in zip(epoch0_a, epoch1_a))

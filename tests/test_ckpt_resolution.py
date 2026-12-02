"""latest_last_ckpt: Lightning writes last.ckpt, then last-v1.ckpt, ... on
re-runs into the same directory; the newest by mtime belongs to the latest
run and is the one every eval script must load."""

import os
from pathlib import Path

import pytest

from src.utils.ckpt import latest_last_ckpt


def test_picks_newest_by_mtime(tmp_path):
    first = tmp_path / "last.ckpt"
    rerun = tmp_path / "last-v1.ckpt"
    first.touch()
    rerun.touch()
    os.utime(first, (1_000_000, 1_000_000))
    os.utime(rerun, (2_000_000, 2_000_000))
    assert latest_last_ckpt(tmp_path) == rerun
    # mtime, not name, decides: refresh last.ckpt after last-v1.ckpt
    os.utime(first, (3_000_000, 3_000_000))
    assert latest_last_ckpt(str(tmp_path)) == first


def test_single_last_ckpt(tmp_path):
    (tmp_path / "last.ckpt").touch()
    found = latest_last_ckpt(tmp_path)
    assert isinstance(found, Path)
    assert found == tmp_path / "last.ckpt"


def test_empty_dir_raises_with_directory_in_message(tmp_path):
    (tmp_path / "best.ckpt").touch()  # only last*.ckpt counts
    with pytest.raises(FileNotFoundError) as exc:
        latest_last_ckpt(tmp_path)
    assert str(tmp_path) in str(exc.value)

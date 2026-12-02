"""Checkpoint path resolution.

Lightning saves `last.ckpt` by default; re-running in the same output
directory produces `last-v1.ckpt`, `last-v2.ckpt`, etc. (Lightning does NOT
overwrite). The most recently modified one belongs to the latest successful
training run, so that is always the one to load.
"""

import os
from pathlib import Path


def latest_last_ckpt(ckpt_dir):
    """Newest last*.ckpt in ckpt_dir by mtime (last.ckpt, last-v1.ckpt, ...)."""
    matches = sorted(Path(ckpt_dir).glob("last*.ckpt"), key=os.path.getmtime)
    if not matches:
        raise FileNotFoundError(f"no last*.ckpt in {ckpt_dir}")
    return matches[-1]

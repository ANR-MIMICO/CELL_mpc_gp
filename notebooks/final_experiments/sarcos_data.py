"""SARCOS loading with explicit train/test protocols.

Every sample of the standard ``sarcos_inv_test.mat`` file also occurs in
``sarcos_inv.mat``. Training on the original files therefore exposes models to
the test samples. Available splits:

- ``duplicate_free`` (default): training rows matching a test input are removed
  (40,035 train / 4,449 test).
- ``blocks_A``, ``blocks_B``, ``blocks_C``: ten held-out contiguous blocks of 445
  samples, with a 50-sample margin removed on both sides (39,034 train / 4,450 test).
- ``original``: the unmodified files (44,484 train / 4,449 test). Its test error is
  not an error on unseen data; use it only to reproduce the earlier results.
"""
from pathlib import Path

import numpy as np
import scipy.io
from scipy.spatial import cKDTree

IN_DIM = 21
SPLITS = ("duplicate_free", "blocks_A", "blocks_B", "blocks_C", "original")
_BLOCK_OFFSET = {"blocks_A": 0.5, "blocks_B": 0.25, "blocks_C": 0.75}


def load_sarcos_raw(dataset_dir, split="duplicate_free"):
    """Return ``(train, test)`` arrays with 21 input columns followed by 7 torques."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; choose from {SPLITS}")
    dataset_dir = Path(dataset_dir)
    train = scipy.io.loadmat(dataset_dir / "sarcos_inv.mat")["sarcos_inv"]
    test = scipy.io.loadmat(dataset_dir / "sarcos_inv_test.mat")["sarcos_inv_test"]
    if split == "original":
        return train, test
    if split == "duplicate_free":
        tree = cKDTree(test[:, :IN_DIM].astype(np.float64))
        distance, _ = tree.query(train[:, :IN_DIM].astype(np.float64))
        return train[distance > 1e-6], test

    n = len(train)
    keep = np.ones(n, dtype=bool)
    held_out = []
    for block in range(10):
        start = int((block + _BLOCK_OFFSET[split]) * n / 10) - 222
        held_out.extend(range(start, start + 445))
        keep[start - 50 : start + 495] = False
    return train[keep], train[held_out]


def stream_order(n, order="file", seed=1):
    """Row order of the training stream.

    ``file``: unchanged; ``blocks``: 40 contiguous blocks in random order;
    ``shuffle``: fully random order, which removes temporal coherence.
    """
    if order == "file":
        return np.arange(n)
    rng = np.random.default_rng(seed)
    block_order = rng.permutation(40)
    if order == "blocks":
        blocks = np.array_split(np.arange(n), 40)
        return np.concatenate([blocks[i] for i in block_order])
    if order == "shuffle":
        return rng.permutation(n)
    raise ValueError(f"Unknown order {order!r}")

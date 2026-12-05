"""Beam search placement for a known grid size.

Fill cells in reading order (left to right, top to bottom). At each cell, extend
every partial solution with every unused piece, score the new seams (left + top
neighbour), and keep only the `width` cheapest partial solutions. Unlike greedy,
an early choice that looks good but leads to bad seams later can still be dropped.
"""
from __future__ import annotations

import numpy as np


def beam_place(D: np.ndarray, rows: int, cols: int, width: int = 300) -> np.ndarray:
    D = np.where(np.isfinite(D), D, 1e12)
    N = D.shape[1]
    grids = np.zeros((1, 0), dtype=np.int64)      # (B, t) pieces placed so far
    used = np.zeros((1, N), dtype=bool)
    cost = np.zeros(1)
    for t in range(rows * cols):
        r, c = divmod(t, cols)
        inc = np.zeros((grids.shape[0], N))
        if c > 0:
            inc += D[0][grids[:, t - 1]]           # piece on the left -> candidate
        if r > 0:
            inc += D[1][grids[:, t - cols]]        # piece above -> candidate
        total = cost[:, None] + inc
        total[used] = np.inf
        flat = total.ravel()
        k = min(width, int(np.isfinite(flat).sum()))
        idx = np.argpartition(flat, k - 1)[:k]
        b, p = np.divmod(idx, N)
        grids = np.concatenate([grids[b], p[:, None]], axis=1)
        used = used[b].copy()
        used[np.arange(k), p] = True
        cost = flat[idx]
    return grids[int(np.argmin(cost))].reshape(rows, cols)

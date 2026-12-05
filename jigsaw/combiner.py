"""Boosted edge score: a gradient-boosted model combining MGC colour and the seam CNN.

Features for each shape-compatible candidate pair (i, j) in direction d:
  MGC cost normalised by the runner-up, CNN cost (-log p), and where j ranks for i
  (and i for j) under each score, plus the grid size.
Output cost = -log P(true neighbour).
"""
from __future__ import annotations

import numpy as np

from .scoring import normalise


def _ranks(C: np.ndarray, axis: int) -> np.ndarray:
    """rank of each entry along an axis (0 = best), inf costs ranked last."""
    return np.argsort(np.argsort(C, axis=axis), axis=axis).astype(np.float32)


def pair_features(D_mgc: np.ndarray, L: np.ndarray, n: int) -> np.ndarray:
    """(2, N, N, F) feature array."""
    Dn = normalise(D_mgc)
    feats = []
    for d in (0, 1):
        f = [np.log(np.clip(Dn[d], 1e-6, 1e6)), np.clip(L[d], 0, 50),
             np.log1p(_ranks(D_mgc[d], 1)), np.log1p(_ranks(D_mgc[d], 0)),
             np.log1p(_ranks(L[d], 1)), np.log1p(_ranks(L[d], 0)),
             np.full(D_mgc[d].shape, n, np.float32)]
        feats.append(np.stack(f, axis=-1))
    return np.stack(feats).astype(np.float32)


def combined_costs(D_mgc: np.ndarray, L: np.ndarray, n: int, clf) -> np.ndarray:
    F = pair_features(D_mgc, L, n)
    out = np.full(D_mgc.shape, np.inf)
    ok = np.isfinite(D_mgc)
    p = clf.predict_proba(F[ok])[:, 1]
    out[ok] = -np.log(np.clip(p, 1e-9, 1.0))
    return out

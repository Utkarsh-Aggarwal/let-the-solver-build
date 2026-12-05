"""Seam patches: what two pieces would look like side by side, tabs filled into holes.

patch(i, j, d): d=0 -> j right of i, d=1 -> j below i (built on transposed pieces, so
both directions give the same format). Output: (S, 2W, 3) uint8, left half = i's edge,
right half = j's edge. Where one piece has a blank (hole), the other piece's tab pixels
are put in -- a tab carries its neighbour's image, so the true pair fills in seamlessly.
"""
from __future__ import annotations

import numpy as np

from .jigshape import Parsed

W = 24   # strip width taken from each piece


def _oriented(p: Parsed, d: int):
    """Full crops and foreground masks, transposed for vertical seams."""
    if d == 0:
        return p.full, p.full_fg
    return p.full.transpose(0, 2, 1, 3), p.full_fg.transpose(0, 2, 1)


def seam_patches(p: Parsed, pairs: np.ndarray, d: int) -> np.ndarray:
    """pairs: (K, 2) array of (i, j). Returns (K, S, 2W, 3) uint8 patches."""
    full, fg = _oriented(p, d)
    S, m = p.S, p.margin
    i, j = pairs[:, 0], pairs[:, 1]
    rows = slice(m, m + S)
    # canvas columns: [S-W, S) from piece i, [S, S+W) from piece j  (in a 2S-wide frame)
    left = full[i][:, rows, m + S - W:m + S].copy()
    left_ok = fg[i][:, rows, m + S - W:m + S].copy()
    right = full[j][:, rows, m:m + W].copy()
    right_ok = fg[j][:, rows, m:m + W].copy()
    # i's tab (outside its right edge) = pixels of j's first m columns
    tab_i = full[i][:, rows, m + S:m + S + m]
    tab_i_ok = fg[i][:, rows, m + S:m + S + m]
    k = min(m, W)
    fill = ~right_ok[:, :, :k] & tab_i_ok[:, :, :k]
    right[:, :, :k][fill] = tab_i[:, :, :k][fill]
    # j's tab (outside its left edge) = pixels of i's last m columns
    tab_j = full[j][:, rows, 0:m]
    tab_j_ok = fg[j][:, rows, 0:m]
    fill = ~left_ok[:, :, W - k:] & tab_j_ok[:, :, m - k:]
    left[:, :, W - k:][fill] = tab_j[:, :, m - k:][fill]
    return np.concatenate([left, right], axis=2)

"""Puzzle generation: cut an image into a grid of square pieces and shuffle them.

Conventions used everywhere in this project
-------------------------------------------
* A puzzle has `rows x cols` cells. Cell index = r * cols + c (row-major).
* `pieces[i]` is the image of piece i, shape (P, P, 3), dtype uint8.
* `truth[i]` is the cell index where piece i really belongs (the answer key).
  Solvers never see `truth`.
* A solution is a `grid` of shape (rows, cols): grid[r, c] = id of the piece
  placed in that cell.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class Puzzle:
    pieces: np.ndarray  # (N, P, P, 3) uint8, shuffled
    truth: np.ndarray   # (N,) int, correct cell for each piece
    rows: int
    cols: int
    name: str = ""

    @property
    def n(self) -> int:
        return self.rows * self.cols

    @property
    def piece_size(self) -> int:
        return self.pieces.shape[1]

    def solved_grid(self) -> np.ndarray:
        """The correct answer, as a grid of piece ids."""
        grid = np.empty(self.n, dtype=int)
        grid[self.truth] = np.arange(self.n)
        return grid.reshape(self.rows, self.cols)


def fit_image(img: np.ndarray, rows: int, cols: int, piece_size: int) -> np.ndarray:
    """Centre-crop to the right aspect ratio, then resize to (rows*P, cols*P)."""
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    img = img[..., :3]
    h, w = img.shape[:2]
    target_ratio = cols / rows
    if w / h > target_ratio:  # too wide -> trim sides
        new_w = int(round(h * target_ratio))
        x0 = (w - new_w) // 2
        img = img[:, x0:x0 + new_w]
    else:                      # too tall -> trim top/bottom
        new_h = int(round(w / target_ratio))
        y0 = (h - new_h) // 2
        img = img[y0:y0 + new_h]
    pil = Image.fromarray(img).resize((cols * piece_size, rows * piece_size), Image.LANCZOS)
    return np.asarray(pil, dtype=np.uint8)


def make_puzzle(img: np.ndarray, rows: int, cols: int, piece_size: int = 28,
                seed: int = 0, name: str = "") -> Puzzle:
    img = fit_image(img, rows, cols, piece_size)
    P = piece_size
    # Cut into cells in row-major order: cells[k] is the piece for cell k.
    cells = (img.reshape(rows, P, cols, P, 3)
                .transpose(0, 2, 1, 3, 4)
                .reshape(rows * cols, P, P, 3))
    rng = np.random.default_rng(seed)
    truth = rng.permutation(rows * cols)   # piece i comes from cell truth[i]
    pieces = cells[truth].copy()
    return Puzzle(pieces=pieces, truth=truth, rows=rows, cols=cols, name=name)


def render(pieces: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Assemble pieces into one image according to `grid` (-1 = empty cell)."""
    rows, cols = grid.shape
    P = pieces.shape[1]
    out = np.full((rows * P, cols * P, 3), 255, dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if grid[r, c] >= 0:
                out[r * P:(r + 1) * P, c * P:(c + 1) * P] = pieces[grid[r, c]]
    return out

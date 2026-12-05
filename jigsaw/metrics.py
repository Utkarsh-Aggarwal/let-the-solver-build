"""Evaluation metrics (mirroring the competition's metrics).

* exact_match   : 1 if every piece is in its correct cell, else 0.
* per_piece     : fraction of pieces in their correct cell ("direct comparison").
* adjacency     : fraction of neighbouring pairs in the grid that are also true
                  neighbours in the same direction ("neighbour comparison").
                  This rewards correct local chunks even if they are shifted.
"""
from __future__ import annotations

import numpy as np

from .puzzle import Puzzle


def check_valid(grid: np.ndarray, puzzle: Puzzle) -> None:
    if grid.shape != (puzzle.rows, puzzle.cols):
        raise ValueError(f"grid shape {grid.shape} != {(puzzle.rows, puzzle.cols)}")
    if sorted(grid.ravel().tolist()) != list(range(puzzle.n)):
        raise ValueError("grid is not a permutation of piece ids")


def per_piece(grid: np.ndarray, puzzle: Puzzle) -> float:
    cells = np.arange(puzzle.n).reshape(puzzle.rows, puzzle.cols)
    return float(np.mean(puzzle.truth[grid] == cells))


def adjacency(grid: np.ndarray, puzzle: Puzzle) -> float:
    t = puzzle.truth[grid]                     # true cell of the piece at each position
    tr, tc = np.divmod(t, puzzle.cols)          # its true row / col
    # horizontal pairs: right piece must be truly one column to the right, same row
    h_ok = (tr[:, 1:] == tr[:, :-1]) & (tc[:, 1:] == tc[:, :-1] + 1)
    # vertical pairs: lower piece must be truly one row below, same column
    v_ok = (tc[1:, :] == tc[:-1, :]) & (tr[1:, :] == tr[:-1, :] + 1)
    total = h_ok.size + v_ok.size
    return float((h_ok.sum() + v_ok.sum()) / total) if total else 1.0


def evaluate(grid: np.ndarray, puzzle: Puzzle) -> dict:
    check_valid(grid, puzzle)
    pp = per_piece(grid, puzzle)
    return {
        "exact": float(pp == 1.0),
        "per_piece": pp,
        "adjacency": adjacency(grid, puzzle),
    }

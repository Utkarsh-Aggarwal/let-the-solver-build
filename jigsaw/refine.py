"""Step 5: tidy up with swaps.

Total cost of a grid = sum of seam costs over all neighbouring pairs.
Repeatedly find the swap of two pieces that lowers total cost the most; stop when
no swap helps. Uses a vectorised "cost of piece p at cell x" table so each round
is a few numpy operations instead of a Python loop over all pairs.
"""
from __future__ import annotations

import numpy as np


UNARY_PENALTY = 1e12   # cost of putting a piece where its flat edges don't allow


def grid_cost(D: np.ndarray, g: np.ndarray, allowed: np.ndarray | None = None) -> float:
    """Sum of seam costs. `allowed[cell, piece]` (optional) adds a big penalty for every
    piece sitting in a cell its shape forbids (e.g. a flat edge facing inwards)."""
    c = float(D[0, g[:, :-1], g[:, 1:]].sum() + D[1, g[:-1, :], g[1:, :]].sum())
    if allowed is not None:
        c += UNARY_PENALTY * float((~allowed[np.arange(g.size), g.ravel()]).sum())
    return c


def _cost_at(D: np.ndarray, g: np.ndarray, allowed: np.ndarray | None = None) -> np.ndarray:
    """table[x, p] = seam cost if piece p sat at cell x, with the current neighbours."""
    R, C = g.shape
    N = D.shape[1]
    t = np.zeros((R, C, N))
    t[:, :-1] += D[0][:, g[:, 1:]].transpose(1, 2, 0)    # neighbour to the right
    t[:, 1:] += D[0][g[:, :-1], :]                        # neighbour to the left
    t[:-1, :] += D[1][:, g[1:, :]].transpose(1, 2, 0)    # neighbour below
    t[1:, :] += D[1][g[:-1, :], :]                        # neighbour above
    t = t.reshape(R * C, N)
    if allowed is not None:
        t = t + UNARY_PENALTY * (~allowed)
    return t


def swap_refine(D: np.ndarray, grid: np.ndarray, max_rounds: int = 1000,
                allowed: np.ndarray | None = None) -> np.ndarray:
    g = grid.copy()
    D = np.where(np.isfinite(D), D, 1e12)
    flat = g.ravel()  # view into g
    cur = grid_cost(D, g, allowed)
    for _ in range(max_rounds):
        t = _cost_at(D, g, allowed)
        here = t[np.arange(flat.size), flat]               # current cost at each cell
        # approx gain of swapping cells x and y (exact unless x, y are neighbours)
        delta = t[:, flat] + t[:, flat].T - here[:, None] - here[None, :]
        np.fill_diagonal(delta, 0)
        improved = False
        for idx in np.argsort(delta, axis=None)[:20]:        # check the top few exactly
            if delta.flat[idx] >= -1e-9:
                break
            x, y = divmod(int(idx), flat.size)
            flat[x], flat[y] = flat[y], flat[x]
            new = grid_cost(D, g, allowed)
            if new < cur - 1e-9:
                cur, improved = new, True
                break
            flat[x], flat[y] = flat[y], flat[x]              # undo
        if not improved:
            break
    return g


# ---------------------------------------------------------------- chunk repair
def trusted_segments(grid: np.ndarray, bb: np.ndarray, min_size: int = 2) -> list[list[tuple]]:
    """Connected groups of cells where every link used is a best-buddy pair.
    Returns lists of (r, c) cells, biggest first."""
    R, C = grid.shape
    label = -np.ones((R, C), dtype=int)
    segs = []
    for r in range(R):
        for c in range(C):
            if label[r, c] >= 0:
                continue
            stack, seg = [(r, c)], []
            label[r, c] = len(segs)
            while stack:
                y, x = stack.pop()
                seg.append((y, x))
                for dy, dx, d, fwd in ((0, 1, 0, True), (0, -1, 0, False), (1, 0, 1, True), (-1, 0, 1, False)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < R and 0 <= xx < C and label[yy, xx] < 0:
                        a, b = (grid[y, x], grid[yy, xx]) if fwd else (grid[yy, xx], grid[y, x])
                        if bb[d, a, b]:
                            label[yy, xx] = len(segs)
                            stack.append((yy, xx))
            segs.append(seg)
    segs = [s for s in segs if len(s) >= min_size]
    return sorted(segs, key=len, reverse=True)


def slide(grid: np.ndarray, cells: list[tuple], dr: int, dc: int) -> np.ndarray | None:
    """Move the chunk `cells` by (dr, dc). Pieces in the way move, in order, into
    the space the chunk left behind. Returns None if the chunk would leave the grid."""
    R, C = grid.shape
    S = set(cells)
    target = {(r + dr, c + dc) for r, c in cells}
    if any(not (0 <= r < R and 0 <= c < C) for r, c in target):
        return None
    new = grid.copy()
    for r, c in cells:
        new[r + dr, c + dc] = grid[r, c]
    for t in target - S:                       # displaced pieces
        y, x = t[0] - dr, t[1] - dc
        while (y, x) in target:                # walk back until we reach a vacated cell
            y, x = y - dr, x - dc
        new[y, x] = grid[t]
    return new


def chunk_repair(D: np.ndarray, grid: np.ndarray, bb: np.ndarray,
                 max_segments: int = 12, max_rounds: int = 30,
                 wrap: bool = False, allowed: np.ndarray | None = None) -> np.ndarray:
    """Repeatedly apply the single chunk slide that lowers total seam cost the most."""
    D = np.where(np.isfinite(D), D, 1e12)
    g = grid.copy()
    R, C = g.shape
    cur = grid_cost(D, g, allowed)
    for _ in range(max_rounds):
        best, best_cost = None, cur
        segs = [s for s in trusted_segments(g, bb) if len(s) < R * C][:max_segments]
        # moves: each chunk alone, plus the 2 / 3 / all biggest chunks moving together
        groups = segs + [sum(segs[:k], []) for k in (2, 3, len(segs)) if k <= len(segs) and k > 1]
        cands = []
        for seg in groups:
            for dr in range(-R + 1, R):
                for dc in range(-C + 1, C):
                    if dr or dc:
                        cands.append(slide(g, seg, dr, dc))
        # whole-picture wrap-around shifts (top rows to the bottom, etc.)
        # (off by default: it can hide a bad seam at the picture's edge, where it is not scored)
        if wrap:
            cands += [np.roll(g, s, axis=0) for s in range(1, R)]
            cands += [np.roll(g, s, axis=1) for s in range(1, C)]
        for cand in cands:
            if cand is None:
                continue
            cost = grid_cost(D, cand, allowed)
            if cost < best_cost - 1e-9:
                best, best_cost = cand, cost
        if best is None:
            break
        g, cur = best, best_cost
    return g


def trim_and_refill(D, Dn, bb, grid, max_keep: int = 3) -> np.ndarray:
    """Keep the biggest trusted chunk(s), remove every other piece, rebuild the rest.
    Tries keeping 1, 2, ... max_keep chunks; returns the cheapest result (or the input)."""
    from .placer import place
    Dsafe = np.where(np.isfinite(D), D, 1e12)
    best, best_cost = grid, grid_cost(Dsafe, grid)
    segs = trusted_segments(grid, bb)
    for k in range(1, min(max_keep, len(segs)) + 1):
        fixed = [(r, c, int(grid[r, c])) for seg in segs[:k] for r, c in seg]
        if len(fixed) == grid.size:
            continue
        g = place(Dn, *grid.shape, mode="confidence", bb=bb, fixed=fixed)
        if g.shape != grid.shape:      # kept chunks' layout couldn't fit: skip
            continue
        cost = grid_cost(Dsafe, g)
        if cost < best_cost - 1e-9:
            best, best_cost = g, cost
    return best

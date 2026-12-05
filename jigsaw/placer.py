"""Step 4: build the puzzle one piece at a time.

We grow the puzzle on a big empty canvas starting from a seed piece. At each step
we look at every empty slot touching the built region (the "frontier") and pick
a (slot, piece). The final size (rows x cols) is known, so a slot is only allowed
if the built region would still fit inside rows x cols.

Modes:
  "greedy"     : pick the (slot, piece) with the lowest average seam cost.
  "confidence" : first place any piece that is a best buddy of ALL its placed
                 neighbours; otherwise pick the slot where the winner beats the
                 runner-up by the biggest margin (most confident decision first).
"""
from __future__ import annotations

import numpy as np

# (dr, dc, direction index into D, neighbour-is-after-slot?)
# For a slot s and a placed neighbour n:
#   n right of s -> cost D[0, p, n]  | n left of s  -> D[0, n, p]
#   n below s    -> cost D[1, p, n]  | n above s    -> D[1, n, p]
_NEIGH = [(0, 1, 0, True), (0, -1, 0, False), (1, 0, 1, True), (-1, 0, 1, False)]


def _slot_costs(D, canvas, r, c):
    """Average cost of every piece in slot (r, c) given its placed neighbours,
    plus per-neighbour info for the best-buddy test."""
    H, W = canvas.shape
    total, k, links = 0.0, 0, []
    for dr, dc, d, after in _NEIGH:
        rr, cc = r + dr, c + dc
        if 0 <= rr < H and 0 <= cc < W and canvas[rr, cc] >= 0:
            n = canvas[rr, cc]
            total = total + (D[d, :, n] if after else D[d, n, :])
            k += 1
            links.append((d, n, after))
    if k == 0:
        return None, 0, links
    return total / k, k, links


def buddy_counts(bb: np.ndarray) -> np.ndarray:
    """How many best buddies each piece has (over all 4 sides)."""
    return bb.sum(axis=2).sum(axis=0) + bb.sum(axis=1).sum(axis=0)


def place(D: np.ndarray, rows: int, cols: int, mode: str = "greedy",
          bb: np.ndarray | None = None, seed: int | None = None,
          fixed: list[tuple[int, int, int]] | None = None) -> np.ndarray:
    """Grow a solution. `fixed` = optional list of (r, c, piece) already placed
    (e.g. trusted chunks kept from an earlier attempt); growth continues around them."""
    N = D.shape[1]
    H, W = 2 * rows + 1, 2 * cols + 1
    canvas = -np.ones((H, W), dtype=int)
    unplaced = np.ones(N, dtype=bool)

    # Seed: the piece with the most best buddies (most "anchored" piece).
    if fixed:
        mr = min(r for r, _, _ in fixed)
        mc = min(c for _, c, _ in fixed)
        for r, c, p in fixed:
            canvas[r - mr + rows // 2, c - mc + cols // 2] = p
            unplaced[p] = False
    else:
        if seed is None:
            seed = int(buddy_counts(bb).argmax()) if bb is not None else 0
        canvas[rows, cols] = seed
        unplaced[seed] = False
    ys, xs = np.nonzero(canvas >= 0)
    r0, r1, c0, c1 = ys.min(), ys.max(), xs.min(), xs.max()

    for _ in range(int(unplaced.sum())):
        best = None   # (priority tuple, r, c, piece) -- larger priority wins
        for r in range(max(r1 - rows + 1, 0), min(r0 + rows, H)):
            for c in range(max(c1 - cols + 1, 0), min(c0 + cols, W)):
                if canvas[r, c] >= 0:
                    continue
                cost, k, links = _slot_costs(D, canvas, r, c)
                if k == 0:
                    continue
                cost = np.where(unplaced, cost, np.inf)
                order = np.argpartition(cost, 1)[:2] if unplaced.sum() > 1 else [int(cost.argmin())] * 2
                p1, p2 = sorted(order, key=lambda p: cost[p])
                c1v, c2v = cost[p1], cost[p2]
                if mode == "greedy":
                    prio = (-c1v,)
                else:
                    buddy = bb is not None and all(
                        bb[d, p1, n] if after else bb[d, n, p1] for d, n, after in links)
                    margin = (c2v - c1v) if np.isfinite(c2v) else np.inf
                    prio = (buddy, k if buddy else 0, margin)
                if best is None or prio > best[0]:
                    best = (prio, r, c, int(p1))
        _, r, c, p = best
        canvas[r, c] = p
        unplaced[p] = False
        r0, r1, c0, c1 = min(r0, r), max(r1, r), min(c0, c), max(c1, c)

    return canvas[r0:r1 + 1, c0:c1 + 1].copy()

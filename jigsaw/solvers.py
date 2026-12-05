"""Solvers. Every solver has the same signature:

    solve(pieces, rows, cols) -> grid   (rows x cols array of piece ids)

They see only the shuffled pieces, never the answer key.
New versions (v1, v2, ...) get registered in SOLVERS.
"""
from __future__ import annotations

import numpy as np


def random_solver(pieces: np.ndarray, rows: int, cols: int, seed: int | None = None) -> np.ndarray:
    """Sanity-check baseline: place pieces at random. Expected per-piece ~ 1/N."""
    if seed is None:  # deterministic but different for every puzzle
        seed = int(pieces[:, 0, 0].astype(np.int64).sum())
    rng = np.random.default_rng(seed)
    return rng.permutation(rows * cols).reshape(rows, cols)


def identity_solver(pieces: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Leave pieces in shuffled order (another ~1/N baseline)."""
    return np.arange(rows * cols).reshape(rows, cols)


SOLVERS = {
    "random": random_solver,
    "identity": identity_solver,
}


# ---------------------------------------------------------------- classic versions
from .placer import buddy_counts, place        # noqa: E402
from .refine import grid_cost, swap_refine     # noqa: E402
from .scoring import best_buddies, normalise, pair_costs  # noqa: E402


def v1(pieces, rows, cols):
    """Raw boundary colour difference + plain greedy."""
    return place(pair_costs(pieces, "ssd"), rows, cols, mode="greedy")


def v2(pieces, rows, cols):
    """+ trend prediction (MGC) instead of raw difference."""
    return place(pair_costs(pieces, "mgc"), rows, cols, mode="greedy")


def v3(pieces, rows, cols):
    """+ confidence normalisation (best vs runner-up) and best-buddy seed."""
    D = pair_costs(pieces, "mgc")
    Dn = normalise(D)
    return place(Dn, rows, cols, mode="greedy", bb=best_buddies(D))


def v4(pieces, rows, cols):
    """+ confidence-first order: best buddies first, then the clearest decision."""
    D = pair_costs(pieces, "mgc")
    return place(normalise(D), rows, cols, mode="confidence", bb=best_buddies(D))


def v5(pieces, rows, cols, n_starts: int = 5):
    """+ several starting pieces (keep the lowest total cost) + swap refinement.

    Diagnosis on v4 showed the true answer almost always has LOWER total seam cost
    than our wrong answers, so trying several starts and keeping the cheapest helps.
    Swaps use the raw MGC cost (swapping on normalised cost made things worse).
    """
    D = pair_costs(pieces, "mgc")
    Dn, bb = normalise(D), best_buddies(D)
    seeds = np.argsort(-buddy_counts(bb), kind="stable")[:n_starts]
    best, best_cost = None, np.inf
    for s in seeds:
        g = swap_refine(D, place(Dn, rows, cols, mode="confidence", bb=bb, seed=int(s)))
        cost = grid_cost(np.where(np.isfinite(D), D, 1e12), g)
        if cost < best_cost:
            best, best_cost = g, cost
    return best


SOLVERS.update({"v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5})


from .beam import beam_place  # noqa: E402
from .refine import chunk_repair, trim_and_refill  # noqa: E402


def v6(pieces, rows, cols, n_starts: int = 5, max_loops: int = 10, beam: int = 300,
       wrap: bool = False):
    """Two searches (v5 greedy, beam search) -> keep the cheaper -> repair loop.
    Repair loop: slide trusted chunks, trim-and-refill, single swaps; stop when
    total seam cost stops going down."""
    D = pair_costs(pieces, "mgc")
    Dn, bb = normalise(D), best_buddies(D)
    Dsafe = np.where(np.isfinite(D), D, 1e12)
    starts = [v5(pieces, rows, cols, n_starts)]
    if beam:
        starts.append(swap_refine(D, beam_place(D, rows, cols, beam)))
    g = min(starts, key=lambda x: grid_cost(Dsafe, x))
    cost = grid_cost(Dsafe, g)
    for _ in range(max_loops):
        g = chunk_repair(D, g, bb, wrap=wrap)
        g = trim_and_refill(D, Dn, bb, g)
        g = swap_refine(D, g)
        new = grid_cost(Dsafe, g)
        if new >= cost - 1e-9:
            break
        cost = new
    return g


SOLVERS["v6"] = v6


SOLVERS["v6_wrap"] = lambda p, r, c: v6(p, r, c, wrap=True)

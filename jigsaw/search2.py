"""Search v2: a second, different search run next to the frozen v1 search; the cheaper answer wins.

v1 (jigshape.solve) builds the picture in reading order with a beam. If an early row goes
wrong, everything after it is wrong ("collapse"). v2 adds an order-free search:

  1. merge:  join pieces into chunks, most confident pair first (Kruskal style, as in
             Gallagher 2012), but a join is refused if it breaks ANY hard rule: two pieces on
             one cell, chunk bigger than the grid, a tab/blank mismatch between touching
             pieces, or no position left where every piece's flat edges face the border.
  2. anchor: chunks with exactly one legal position (the flat edges pin them) are fixed.
  3. fill:   beam search over the remaining cells, looking ahead to fixed neighbours.
  4. repair: the same chunk-slide + swap repair as v1.
  5. polish: large-neighbourhood search: cells around doubtful seams are freed and re-solved
             exactly (CP-SAT, minimum total seam cost) with all other cells fixed.

The final answer is whichever of {v1 answer, v2 answer} has the lower total seam cost. No
ground truth is used anywhere.
"""
from __future__ import annotations

import numpy as np

from . import jigshape as J
from .refine import chunk_repair, grid_cost, swap_refine
from .scoring import best_buddies, normalise

BIG = 1e12


# ---------------------------------------------------------------- 1. merge
def _feasible(cells: dict, A3: np.ndarray, R: int, C: int) -> list[tuple[int, int]]:
    """All (tr, tc) shifts that put every piece of the chunk on a cell its flat edges allow.
    cells: {piece: (r, c)} with min r = min c = 0."""
    ids = np.fromiter(cells.keys(), int)
    rc = np.array([cells[i] for i in ids])
    h, w = rc[:, 0].max() + 1, rc[:, 1].max() + 1
    if h > R or w > C:
        return []
    out = []
    for tr in range(R - h + 1):
        for tc in range(C - w + 1):
            if A3[ids, rc[:, 0] + tr, rc[:, 1] + tc].all():
                out.append((tr, tc))
    return out


def merge_chunks(D: np.ndarray, A: np.ndarray, R: int, C: int, top: int = 2,
                 max_ratio: float = 1.0) -> list[dict]:
    """Kruskal-style merging with hard-rule checks. Returns chunks as {piece: (r, c)}."""
    N = D.shape[1]
    A3 = A.T.reshape(N, R, C)                      # A3[i, r, c]: may piece i sit at (r, c)?
    Dn = normalise(D)
    fin = np.isfinite(D)
    cand = []
    for d in range(2):
        order = np.argsort(Dn[d], axis=1)[:, :top]
        for i in range(N):
            for j in order[i]:
                if fin[d, i, j] and Dn[d, i, j] <= max_ratio:
                    cand.append((float(Dn[d, i, j]), d, i, int(j)))
    cand.sort()
    comp = list(range(N))                          # piece -> chunk id
    chunks = {i: {i: (0, 0)} for i in range(N)}    # chunk id -> {piece: (r, c)}
    for _, d, i, j in cand:
        a, b = comp[i], comp[j]
        if a == b:
            continue
        ca, cb = chunks[a], chunks[b]
        ri, ci = ca[i]
        rj, cj = cb[j]
        dr, dc = ri + (d == 1) - rj, ci + (d == 0) - cj     # shift for chunk b
        moved = {k: (r + dr, c + dc) for k, (r, c) in cb.items()}
        occ = {v: k for k, v in ca.items()}
        if any(v in occ for v in moved.values()):
            continue                                         # two pieces on one cell
        ok = True
        for k, (r, c) in moved.items():                      # every new touching pair must fit
            for (rr, cc, dd, first) in ((r, c - 1, 0, False), (r, c + 1, 0, True),
                                        (r - 1, c, 1, False), (r + 1, c, 1, True)):
                o = occ.get((rr, cc))
                if o is not None and not (fin[dd, k, o] if first else fin[dd, o, k]):
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        new = {**ca, **moved}
        r0 = min(r for r, _ in new.values())
        c0 = min(c for _, c in new.values())
        new = {k: (r - r0, c - c0) for k, (r, c) in new.items()}
        if not _feasible(new, A3, R, C):
            continue
        chunks[a] = new
        del chunks[b]
        for k in new:
            comp[k] = a
    return sorted(chunks.values(), key=len, reverse=True)


# ---------------------------------------------------------------- 2. anchor
def anchor(chunks: list[dict], A: np.ndarray, R: int, C: int, min_size: int = 2) -> np.ndarray:
    """fixed[cell] = piece for chunks with exactly one legal, collision-free position; else -1.
    Biggest chunks first; repeated because fixing one chunk can pin another."""
    N = A.shape[1]
    A3 = A.T.reshape(N, R, C)
    fixed = -np.ones((R, C), int)
    todo = [ch for ch in chunks if len(ch) >= min_size]
    changed = True
    while changed:
        changed = False
        for ch in list(todo):
            free = []
            for tr, tc in _feasible(ch, A3, R, C):
                if all(fixed[r + tr, c + tc] < 0 for r, c in ch.values()):
                    free.append((tr, tc))
            if len(free) == 1:
                tr, tc = free[0]
                for k, (r, c) in ch.items():
                    fixed[r + tr, c + tc] = k
                todo.remove(ch)
                changed = True
    return fixed.ravel()


# ---------------------------------------------------------------- 3. fill
def beam_fill(D: np.ndarray, A: np.ndarray, R: int, C: int, fixed: np.ndarray,
              width: int = 500) -> np.ndarray | None:
    """Reading-order beam where fixed cells are forced, and a free cell's cost already
    includes its seams to fixed neighbours on the right / below (look-ahead)."""
    Ds = np.where(np.isfinite(D), D, 1e15)
    N = D.shape[1]
    is_fixed = np.zeros(N, bool)
    is_fixed[fixed[fixed >= 0]] = True
    grids = np.zeros((1, 0), np.int64)
    used = np.zeros((1, N), bool)
    cost = np.zeros(1)
    for t in range(R * C):
        r, c = divmod(t, C)
        f = fixed[t]
        inc = np.zeros((grids.shape[0], N))
        # seams to earlier cells (skip those already counted by an earlier look-ahead)
        if c > 0 and not (f >= 0 and fixed[t - 1] < 0):
            inc += Ds[0][grids[:, t - 1]]
        if r > 0 and not (f >= 0 and fixed[t - C] < 0):
            inc += Ds[1][grids[:, t - C]]
        if f < 0:                                   # look ahead to fixed neighbours
            if c < C - 1 and fixed[t + 1] >= 0:
                inc += Ds[0][:, fixed[t + 1]][None]
            if r < R - 1 and fixed[t + C] >= 0:
                inc += Ds[1][:, fixed[t + C]][None]
        total = cost[:, None] + inc
        total[used] = np.inf
        if f >= 0:
            mask = np.ones(N, bool)
            mask[f] = False
        else:
            mask = ~A[t] | is_fixed
        total[:, mask] = np.inf
        flat = total.ravel()
        k = min(width, int(np.isfinite(flat).sum()))
        if k == 0:
            return None
        idx = np.argpartition(flat, k - 1)[:k]
        b, pc = np.divmod(idx, N)
        grids = np.concatenate([grids[b], pc[:, None]], axis=1)
        used = used[b].copy()
        used[np.arange(k), pc] = True
        cost = flat[idx]
    return grids[int(np.argmin(cost))].reshape(R, C)


# ---------------------------------------------------------------- 5. polish (LNS)
def doubtful_cells(g: np.ndarray, bb: np.ndarray, grow: int = 1) -> np.ndarray:
    """Cells touching a seam that is not a mutual best-buddy pair, grown by `grow` cells."""
    R, C = g.shape
    bad = np.zeros((R, C), bool)
    h = ~bb[0, g[:, :-1], g[:, 1:]]
    v = ~bb[1, g[:-1], g[1:]]
    bad[:, :-1] |= h; bad[:, 1:] |= h
    bad[:-1] |= v; bad[1:] |= v
    for _ in range(grow):
        b = bad.copy()
        b[1:] |= bad[:-1]; b[:-1] |= bad[1:]; b[:, 1:] |= bad[:, :-1]; b[:, :-1] |= bad[:, 1:]
        bad = b
    return bad


def lns_polish(p, D: np.ndarray, A: np.ndarray, g: np.ndarray, bb: np.ndarray,
               time_limit: float = 20.0, max_free: int = 120, rounds: int = 2,
               K: int = 10, workers: int = 8) -> np.ndarray:
    """Free the doubtful cells and re-solve them exactly (min total seam cost); keep the
    result only if it is cheaper. Repeats with a wider region while it keeps helping."""
    from .exact import exact_min, int_costs
    Ds = np.where(np.isfinite(D), D, BIG)
    Q = int_costs(D)
    cur = grid_cost(Ds, g, A)
    for grow in range(1, rounds + 1):
        free = doubtful_cells(g, bb, grow).ravel()
        if not free.any() or free.sum() > max_free:
            break
        A2 = np.zeros_like(A)
        flat = g.ravel()
        free_pieces = flat[free]
        for c in range(g.size):
            if free[c]:
                A2[c, free_pieces] = A[c, free_pieces]
            else:
                A2[c, flat[c]] = True
        alt = None
        for k in (K, 30):
            alt, _, status = exact_min(p, Q, A2, k, g, time_limit, workers)
            if status != "INFEASIBLE":
                break
        if alt is None:
            continue
        new = grid_cost(Ds, alt, A)
        if new < cur - 1e-9:
            g, cur = alt, new
    return g


# ---------------------------------------------------------------- the v2 search
def _repair(D, A, g, bb, max_loops: int = 5) -> np.ndarray:
    """v1's repair loop: chunk slides + swaps until the cost stops falling."""
    Ds = np.where(np.isfinite(D), D, BIG)
    cost = grid_cost(Ds, g, A)
    for _ in range(max_loops):
        g = chunk_repair(D, g, bb, allowed=A)
        g = swap_refine(D, g, allowed=A)
        new = grid_cost(Ds, g, A)
        if new >= cost - 1e-9:
            break
        cost = new
    return g


def cp_fill(p, D, A, fixed: np.ndarray, hint: np.ndarray, time_limit: float = 20.0,
            k_list=(10, 30)) -> np.ndarray | None:
    """Exact min-cost CP over the cells that are not fixed (fixed[cell] = piece or -1)."""
    from .exact import exact_min, int_costs
    A2 = A.copy()
    for c in np.flatnonzero(fixed >= 0):
        A2[c] = False
        A2[:, fixed[c]] = False
        A2[c, fixed[c]] = True
    Q = int_costs(D)
    for K in k_list:
        g, _, status = exact_min(p, Q, A2, K, hint, time_limit)
        if status != "INFEASIBLE":
            return g
    return None


def anchored_search(p, D, A, width: int = 500, max_ratio: float = 0.6):
    """Steps 1-3 of the order-free search (merge, anchor, fill). Returns a grid or None."""
    R, C = J.grid_rc(p)
    fixed = anchor(merge_chunks(D, A, R, C, max_ratio=max_ratio), A, R, C)
    if not (fixed >= 0).any():
        return None
    g = beam_fill(D, A, R, C, fixed, width)
    Ds = np.where(np.isfinite(D), D, BIG)
    if g is None or grid_cost(Ds, g, A) >= BIG:      # beam hit a dead end: fill exactly
        g = cp_fill(p, D, A, fixed, g if g is not None else np.arange(R * C).reshape(R, C))
    return g


def solve2(p, width: int = 500, g1: np.ndarray | None = None, polish: bool = True,
           info: dict | None = None, low_conf: float = 0.8, n_repair: int = 2) -> np.ndarray:
    """Search v2. Candidates: the frozen v1 answer; the best answers of a 16-beam portfolio
    (repaired); on low confidence, the anchored order-free search; a CP polish of the best.
    The answer with the lowest total seam cost wins (ties: the earlier candidate, v1 first)."""
    D = J.pair_costs_shaped(p)
    A = J.allowed_positions(p)
    R, C = J.grid_rc(p)
    Ds = np.where(np.isfinite(D), D, BIG)
    bb = best_buddies(D)
    cost = lambda g: grid_cost(Ds, g, A)
    cands = []
    if g1 is None:
        try:
            g1 = J.solve(p, width)
        except Exception:                 # v1 found nothing valid: rely on the portfolio
            g1 = None
    if g1 is not None:
        cands.append(("v1", g1))
    pf = [x for x in beam_portfolio(D, A, R, C, width) if x[2] < BIG]
    for name, g, _ in pf[:n_repair]:
        cands.append((name, _repair(D, A, g, bb)))
    if not cands:
        raise RuntimeError("no search produced an arrangement")
    best = min(cands, key=lambda x: cost(x[1]))[1]
    if cost(best) >= BIG or J.buddy_fraction(bb, best) < low_conf:
        try:
            g = anchored_search(p, D, A, width)
            if g is not None and cost(g) < BIG:
                cands.append(("anchor", _repair(D, A, g, bb)))
        except Exception:
            pass
    if polish:
        best = min(cands, key=lambda x: cost(x[1]))
        if cost(best[1]) < BIG:
            try:
                cands.append((best[0] + "+lns", lns_polish(p, D, A, best[1], bb)))
            except Exception:
                pass
    costs = [cost(g) for _, g in cands]
    k = int(np.argmin(costs))
    if info is not None:
        info.update(chosen=cands[k][0], costs={n: c for (n, _), c in zip(cands, costs)})
    return cands[k][1]


# ---------------------------------------------------------------- regret beam
def piece_bounds(D: np.ndarray, A: np.ndarray, R: int, C: int) -> np.ndarray:
    """h[t, j]: the least piece j could ever pay for its left + top seams at cell t
    (its cheapest compatible left neighbour + cheapest compatible top neighbour)."""
    Ds = np.where(np.isfinite(D), D, 1e15)
    hl, ht = Ds[0].min(axis=0), Ds[1].min(axis=0)
    r, c = np.divmod(np.arange(R * C), C)
    return (c > 0)[:, None] * hl[None] + (r > 0)[:, None] * ht[None]


def beam_regret(D: np.ndarray, A: np.ndarray, R: int, C: int, width: int = 500) -> np.ndarray:
    """Reading-order beam ranked by REGRET = cost paid so far minus the least those pieces
    could have paid anywhere. Plain cost ranking prefers partial answers that spend the
    'easy' pieces (flat sky, cheap everywhere) first and collapse later; regret ranking
    charges each piece only for how much worse than its own best fit it sits (an A*-style
    bound on the pieces still to come). The returned grid is the one with least regret."""
    Ds = np.where(np.isfinite(D), D, 1e15)
    N = D.shape[1]
    h = piece_bounds(D, A, R, C)
    grids = np.zeros((1, 0), np.int64)
    used = np.zeros((1, N), bool)
    cost = np.zeros(1)
    for t in range(R * C):
        r, c = divmod(t, C)
        inc = np.zeros((grids.shape[0], N))
        if c > 0:
            inc += Ds[0][grids[:, t - 1]]
        if r > 0:
            inc += Ds[1][grids[:, t - C]]
        total = cost[:, None] + inc - h[t][None]
        total[used] = np.inf
        total[:, ~A[t]] = np.inf
        flat = total.ravel()
        k = min(width, int(np.isfinite(flat).sum()))
        if k == 0:
            raise RuntimeError("no piece fits")
        idx = np.argpartition(flat, k - 1)[:k]
        b, pc = np.divmod(idx, N)
        grids = np.concatenate([grids[b], pc[:, None]], axis=1)
        used = used[b].copy()
        used[np.arange(k), pc] = True
        cost = flat[idx]
    return grids[int(np.argmin(cost))].reshape(R, C)


# ---------------------------------------------------------------- beam portfolio
def _orient(D: np.ndarray, A: np.ndarray, R: int, C: int, h: bool, v: bool, tr: bool):
    """View the puzzle mirrored (h, v) and/or transposed (tr); returns D', A', R', C'."""
    D2, A2 = J._flip(D, A, R, C, h, v)
    if tr:
        D2 = D2[::-1].copy()
        cells = np.arange(R * C).reshape(R, C).T
        A2 = A2[cells.ravel()]
        R, C = C, R
    return D2, A2, R, C


def _unorient(g: np.ndarray, h: bool, v: bool, tr: bool) -> np.ndarray:
    if tr:
        g = g.T
    if h:
        g = g[:, ::-1]
    if v:
        g = g[::-1, :]
    return np.ascontiguousarray(g)


def beam_portfolio(D: np.ndarray, A: np.ndarray, R: int, C: int, width: int = 500,
                   rankings=("plain", "regret")) -> list[tuple[str, np.ndarray, float]]:
    """Beam from every corner, row-major and column-major (8 views), with plain-cost and
    regret ranking: 16 cheap, differently-biased searches. Returns (name, grid, cost)
    sorted by total seam cost, duplicates removed."""
    Ds = np.where(np.isfinite(D), D, BIG)
    out, seen = [], set()
    for tr in (False, True):
        for h in (False, True):
            for v in (False, True):
                D2, A2, R2, C2 = _orient(D, A, R, C, h, v, tr)
                for rk in rankings:
                    try:
                        g = (J.beam_solve(D2, A2, R2, width, cols=C2) if rk == "plain"
                             else beam_regret(D2, A2, R2, C2, width))
                    except RuntimeError:
                        continue
                    g = _unorient(g, h, v, tr)
                    key = g.tobytes()
                    if key not in seen:
                        seen.add(key)
                        out.append((f"{rk}{'T' if tr else ''}{'H' if h else ''}{'V' if v else ''}",
                                    g, grid_cost(Ds, g, A)))
    return sorted(out, key=lambda x: x[2])


def solve_layout(path, n: int, width: int = 500):
    """Read + solve one JigShape layout with search v2. If the format-specific reader or the
    solver raises, fall back to the robust reader (rung L2 of jigsaw/pipeline.py).
    Returns (parsed or None, grid, rung)."""
    try:
        p = J.parse_layout(path, n)
        return p, solve2(p, width), "L1"
    except Exception:
        from .robust_reader import read_and_solve
        p, g = read_and_solve(path, n, n, width=width)
        return p, g, "L2"


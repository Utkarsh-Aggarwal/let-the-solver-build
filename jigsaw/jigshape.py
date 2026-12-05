"""JigShape puzzles (the competition format): read layout.png, read piece shapes,
solve with shape rules as hard constraints and colour as the score.

Layout facts (measured on the validation set):
  * background is exactly (240, 240, 240)
  * each piece body is a 128x128 square; pieces sit on a regular display grid in ID order
  * tabs stick out of the body, blanks are holes cut into it (filled with background)
  * no rotation
Edge order everywhere: 0=top, 1=right, 2=bottom, 3=left. Codes: FLAT=0, TAB=1, BLANK=2.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .scoring import _inv_cov

BG = np.array([240, 240, 240])
FLAT, TAB, BLANK = 0, 1, 2
SIDES = ["top", "right", "bottom", "left"]
CODE = {"flat": FLAT, "tab": TAB, "blank": BLANK}


@dataclass
class Parsed:
    n: int                 # grid size (n x n)
    bodies: np.ndarray     # (N, 128, 128, 3) uint8: the square part of each piece
    valid: np.ndarray      # (N, 128, 128) bool: False where a blank hole is cut
    edges: np.ndarray      # (N, 4) best-guess edge codes (top, right, bottom, left)
    S: int = 128           # body size in pixels
    masks: np.ndarray | None = None   # (N, 4) bit sets of possible codes (1=flat, 2=tab, 4=blank)
    full: np.ndarray | None = None    # (N, S+2m, S+2m, 3) piece incl. its tabs (margin m around body)
    full_fg: np.ndarray | None = None # (N, S+2m, S+2m) True where the crop shows the piece (not background)
    margin: int = 0                   # m = tab depth for this grid size
    rows: int = 0                     # grid rows (0 -> n); rectangular grids set rows != cols
    cols: int = 0                     # grid cols (0 -> n)
    notes: list | None = None         # reader warnings (e.g. "IDs assumed in reading order")


def grid_rc(p: "Parsed") -> tuple[int, int]:
    return (p.rows or p.n, p.cols or p.n)


def _runs(frac: np.ndarray, thr: float) -> list[tuple[int, int]]:
    on = frac > thr
    out, s = [], None
    for i, v in enumerate(on):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i)); s = None
    if s is not None:
        out.append((s, len(on)))
    return out


def parse_layout(path: str | Path, n: int, S: int = 128) -> Parsed:
    im = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    fg = np.abs(im - BG).sum(-1) > 0                     # True = not background
    # Layout geometry is fixed: width = n * pitch + 12, body starts (pitch - S) / 2 into
    # each display cell (measured on all grid sizes). Computing positions from the width
    # is safer than detecting them, which fails on photos with background-coloured areas.
    pitch = (im.shape[1] - 12) / n
    off = (pitch - S) / 2
    xs = [int(round(off + i * pitch)) for i in range(n)]
    ys = xs
    N = n * n
    bodies = np.zeros((N, S, S, 3), np.uint8)
    valid = np.zeros((N, S, S), bool)
    edges = np.zeros((N, 4), np.int8)
    m, w, dep = S // 2, 12, 14      # zone at the middle of each edge: +-w wide, 2..dep deep
    masks = np.zeros((N, 4), np.int8)
    for pid in range(N):
        y0, x0 = ys[pid // n], xs[pid % n]
        bodies[pid] = im[y0:y0 + S, x0:x0 + S]
        valid[pid] = fg[y0:y0 + S, x0:x0 + S]
        # (outside strip, inside strip) at the middle of each side
        a, b = m - w, m + w
        probes = [
            (fg[y0 - dep:y0 - 2, x0 + a:x0 + b], fg[y0 + 2:y0 + dep, x0 + a:x0 + b]),
            (fg[y0 + a:y0 + b, x0 + S + 2:x0 + S + dep], fg[y0 + a:y0 + b, x0 + S - dep:x0 + S - 2]),
            # bottom: stay shallow outside -- the piece's ID label is printed just below it
            (fg[y0 + S + 2:y0 + S + 8, x0 + a:x0 + b], fg[y0 + S - dep:y0 + S - 2, x0 + a:x0 + b]),
            (fg[y0 + a:y0 + b, x0 - dep:x0 - 2], fg[y0 + a:y0 + b, x0 + 2:x0 + dep]),
        ]
        # strips just inside the edge but BESIDE the hole (holes are at most ~56 px wide):
        # in a real blank these show photo pixels; if they are background too, the photo
        # itself is background-coloured here and an all-background zone proves nothing.
        f0, f1 = m - 46, m - 32
        g0, g1 = m + 32, m + 46
        flanks = [
            np.concatenate([fg[y0 + 2:y0 + 8, x0 + f0:x0 + f1].ravel(), fg[y0 + 2:y0 + 8, x0 + g0:x0 + g1].ravel()]),
            np.concatenate([fg[y0 + f0:y0 + f1, x0 + S - 8:x0 + S - 2].ravel(), fg[y0 + g0:y0 + g1, x0 + S - 8:x0 + S - 2].ravel()]),
            np.concatenate([fg[y0 + S - 8:y0 + S - 2, x0 + f0:x0 + f1].ravel(), fg[y0 + S - 8:y0 + S - 2, x0 + g0:x0 + g1].ravel()]),
            np.concatenate([fg[y0 + f0:y0 + f1, x0 + 2:x0 + 8].ravel(), fg[y0 + g0:y0 + g1, x0 + 2:x0 + 8].ravel()]),
        ]
        for s, (outside, inside) in enumerate(probes):
            if outside.mean() > 0.1:          # photo pixels outside the body: a tab
                edges[pid, s], masks[pid, s] = TAB, 2
            elif inside.mean() > 0.1:         # nothing outside, photo inside: flat
                edges[pid, s], masks[pid, s] = FLAT, 1
            else:                             # background on both sides: a hole...
                edges[pid, s], masks[pid, s] = BLANK, 4
                if flanks[s].mean() < 0.5:    # ...unless the photo here is background-coloured
                    masks[pid, s] = 1 | 2 | 4
    # crops including tabs: tab depth = (pitch - S - 12) / 2 (19, 25, 30, 35 for 4..16)
    mg = int(round((pitch - S - 12) / 2))
    full = np.stack([im[ys[i // n] - mg:ys[i // n] + S + mg, xs[i % n] - mg:xs[i % n] + S + mg]
                     for i in range(N)]).astype(np.uint8)
    full_fg = np.stack([fg[ys[i // n] - mg:ys[i // n] + S + mg, xs[i % n] - mg:xs[i % n] + S + mg]
                        for i in range(N)])
    return Parsed(n=n, bodies=bodies, valid=valid, edges=edges, S=S, masks=masks,
                  full=full, full_fg=full_fg, margin=mg)


# ---------------------------------------------------------------- colour cost
def _seam_rows(valid: np.ndarray, S: int) -> np.ndarray:
    """Rows of the right/left edge that are never touched by a tab/blank, for any piece."""
    hole = ~valid[:, :, [0, 1, S - 2, S - 1]].all(axis=2)    # (N, S): rows with a hole near the side
    keep = ~hole.any(axis=0)
    keep[:2] = keep[-2:] = False
    return keep


def _mgc_lr_masked(A: np.ndarray, rows: np.ndarray, trim: int = 0) -> np.ndarray:
    """MGC (Gallagher 2012) for 'j right of i', using only rows away from the tab/blank."""
    A = A[:, rows].astype(np.float64)
    # trim > 0: compare pixels `trim` px inside the edge (outermost pixels can be blended
    # with the background after resizing/JPEG). The gap is bridged by MGC's gradient model.
    right, right2 = A[:, :, -1 - trim], A[:, :, -2 - trim]
    left, left2 = A[:, :, trim], A[:, :, 1 + trim]
    mu_i, Si = _inv_cov(right - right2)
    mu_j, Sj = _inv_cov(left - left2)
    G = left[None] - right[:, None]
    d1 = G - mu_i[:, None, None]
    d2 = -G - mu_j[None, :, None]
    return (np.einsum("ijpa,iab,ijpb->ij", d1, Si, d1)
            + np.einsum("ijpa,jab,ijpb->ij", d2, Sj, d2))


MIN_SEAM_ROWS = 16      # pairs with fewer usable rows than this get counted in pair_row_counts


def _side_rows(valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, S) masks: rows whose 2 outermost right / left pixels are photo, not hole."""
    S = valid.shape[1]
    vr = valid[:, :, -2:].all(axis=2)
    vl = valid[:, :, :2].all(axis=2)
    vr[:, :2] = vr[:, -2:] = vl[:, :2] = vl[:, -2:] = False
    return vr, vl


def _mgc_lr_pairmask(A: np.ndarray, valid: np.ndarray, trim: int = 0,
                     scale: float = 64.0) -> tuple[np.ndarray, np.ndarray]:
    """MGC for 'j right of i', using for each pair only the rows that are free of a
    tab/blank on BOTH touching edges (i's right side and j's left side).
    Returns (cost, row_count). cost = mean per-row MGC term * scale, so pairs with
    different row counts are comparable (scale 64 ~ the old mask's typical row count)."""
    A = A.astype(np.float64)
    vr, vl = _side_rows(valid)
    right, right2 = A[:, :, -1 - trim], A[:, :, -2 - trim]          # (N, S, 3)
    left, left2 = A[:, :, trim], A[:, :, 1 + trim]
    N = len(A)
    mu_i = np.zeros((N, 3)); Si = np.zeros((N, 3, 3))
    mu_j = np.zeros((N, 3)); Sj = np.zeros((N, 3, 3))
    for k in range(N):              # each piece's gradient model from its own clean rows
        rr = vr[k] if vr[k].sum() >= 3 else np.ones(A.shape[1], bool)
        ll = vl[k] if vl[k].sum() >= 3 else np.ones(A.shape[1], bool)
        m, s = _inv_cov((right[k] - right2[k])[rr][None]); mu_i[k], Si[k] = m[0], s[0]
        m, s = _inv_cov((left[k] - left2[k])[ll][None]); mu_j[k], Sj[k] = m[0], s[0]
    G = left[None] - right[:, None]                                  # (N, N, S, 3)
    d1 = G - mu_i[:, None, None]
    d2 = -G - mu_j[None, :, None]
    per_row = (np.einsum("ijpa,iab,ijpb->ijp", d1, Si, d1)
               + np.einsum("ijpa,jab,ijpb->ijp", d2, Sj, d2))
    W = vr[:, None, :] & vl[None, :, :]                              # (N, N, S)
    cnt = W.sum(axis=2)
    cost = (per_row * W).sum(axis=2) / np.maximum(cnt, 1) * scale
    if (cnt == 0).any():            # no shared clean row: fall back to all rows
        allrow = per_row[:, :, 2:-2].mean(axis=2) * scale
        cost = np.where(cnt == 0, allrow, cost)
    return cost, cnt, (mu_i, Si, mu_j, Sj)


def pair_row_counts(p: Parsed) -> np.ndarray:
    """(2, N, N) number of seam rows each pair's colour cost uses (diagnostic)."""
    _, c0 = _side_counts(p.valid)
    _, c1 = _side_counts(p.valid.transpose(0, 2, 1))
    return np.stack([c0, c1])


def _side_counts(valid):
    vr, vl = _side_rows(valid)
    return None, (vr[:, None, :] & vl[None, :, :]).sum(axis=2)


ROWMASK = "auto"        # default: old mask unless it keeps < 16 rows (dev+dev2 Rule N pass)


def _mgc_seam_patch(p: Parsed, pairs: np.ndarray, d: int, models, scale: float = 64.0) -> np.ndarray:
    """Fallback for pairs sharing < MIN_SEAM_ROWS clean rows: build the seam patch with each
    tab filled into its neighbour's hole (seams.py), so every row has photo on both sides,
    and score it with the SAME MGC (same per-piece gradient models, same mean*scale units)."""
    from .seams import W, seam_patches
    mu_i, Si, mu_j, Sj = models
    P = seam_patches(p, pairs, d).astype(np.float64)[:, 2:-2]        # (K, S-4, 2W, 3)
    right, right2 = P[:, :, W - 1], P[:, :, W - 2]
    left, left2 = P[:, :, W], P[:, :, W + 1]
    i, j = pairs[:, 0], pairs[:, 1]
    G = left - right
    d1 = G - mu_i[i][:, None]
    d2 = -G - mu_j[j][:, None]
    per_row = (np.einsum("kpa,kab,kpb->kp", d1, Si[i], d1)
               + np.einsum("kpa,kab,kpb->kp", d2, Sj[j], d2))
    return per_row.mean(axis=1) * scale


def pair_costs_shaped(p: Parsed, trim: int = 0, rowmask: str | None = None) -> np.ndarray:
    """D[0,i,j]: j right of i; D[1,i,j]: j below i. Shape-incompatible pairs = inf.
    rowmask='pair' (default): rows clean on both touching edges.
    rowmask='global': old behaviour, rows clean on every piece (can keep 0 rows).
    rowmask='auto': global, but pair when global keeps < 16 rows (pre-registered fallback)."""
    D = np.empty((2, len(p.bodies), len(p.bodies)))
    T = p.bodies.transpose(0, 2, 1, 3)
    VT = p.valid.transpose(0, 2, 1)
    mode = rowmask or ROWMASK
    if mode == "auto":     # plan's pre-registered fallback: old mask unless it keeps < 16 rows
        few = min(_seam_rows(p.valid, p.S).sum(), _seam_rows(VT, p.S).sum()) < MIN_SEAM_ROWS
        mode = "pair" if few else "global"
    if mode == "global":
        D[0] = _mgc_lr_masked(p.bodies, _seam_rows(p.valid, p.S), trim)
        D[1] = _mgc_lr_masked(T, _seam_rows(VT, p.S), trim)
    M = p.masks if p.masks is not None else (1 << p.edges).astype(np.int8)  # 0->1, 1->2, 2->4
    tab, blank = (M & 2) > 0, (M & 4) > 0
    ok_h = (tab[:, 1][:, None] & blank[:, 3][None]) | (blank[:, 1][:, None] & tab[:, 3][None])
    ok_v = (tab[:, 2][:, None] & blank[:, 0][None]) | (blank[:, 2][:, None] & tab[:, 0][None])
    if mode != "global":
        for d, (A, V, ok) in enumerate(((p.bodies, p.valid, ok_h), (T, VT, ok_v))):
            D[d], cnt, models = _mgc_lr_pairmask(A, V, trim)
            weak = np.argwhere(ok & (cnt < MIN_SEAM_ROWS))
            if len(weak) and p.full is not None:
                D[d][weak[:, 0], weak[:, 1]] = _mgc_seam_patch(p, weak, d, models)
    D[0][~ok_h] = np.inf
    D[1][~ok_v] = np.inf
    idx = np.arange(len(p.bodies))
    D[:, idx, idx] = np.inf
    return D


def allowed_positions(p: Parsed) -> np.ndarray:
    """allowed[t, i]: can piece i sit at cell t? Flat edges must face out, and only there."""
    R, C = grid_rc(p)
    r, c = np.divmod(np.arange(R * C), C)
    need = np.stack([r == 0, c == C - 1, r == R - 1, c == 0], axis=1)   # (cells, 4) side is border
    M = p.masks if p.masks is not None else (1 << p.edges).astype(np.int8)
    can_flat, can_shape = (M & 1) > 0, (M & 6) > 0                      # (N, 4)
    ok = np.where(need[:, None, :], can_flat[None], can_shape[None])
    return ok.all(axis=2)


# ---------------------------------------------------------------- solver
def beam_solve(D: np.ndarray, allowed: np.ndarray, n: int, width: int = 500,
               cols: int | None = None) -> np.ndarray:
    """Beam search in reading order with hard shape rules (inf costs / disallowed cells).
    Grid is n rows x cols columns (cols defaults to n)."""
    R, C = n, (cols or n)
    BIG = 1e15
    Ds = np.where(np.isfinite(D), D, BIG)
    N = D.shape[1]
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
        total = cost[:, None] + inc
        total[used] = np.inf
        total[:, ~allowed[t]] = np.inf
        flat = total.ravel()
        k = min(width, int(np.isfinite(flat).sum()))
        if k == 0:
            raise RuntimeError("no piece fits: shape reading is probably wrong")
        idx = np.argpartition(flat, k - 1)[:k]
        b, pc = np.divmod(idx, N)
        grids = np.concatenate([grids[b], pc[:, None]], axis=1)
        used = used[b].copy()
        used[np.arange(k), pc] = True
        cost = flat[idx]
    return grids[int(np.argmin(cost))].reshape(R, C)


def buddy_fraction(bb: np.ndarray, g: np.ndarray) -> float:
    """Share of seams in the answer that are mutual best-buddy pairs: a confidence signal
    (high on solved dev puzzles, low on failed ones)."""
    R, C = g.shape
    seams = R * (C - 1) + (R - 1) * C
    return float((bb[0, g[:, :-1], g[:, 1:]].sum() + bb[1, g[:-1], g[1:]].sum()) / max(seams, 1))


SEARCH = {"exact_cp": False, "corners": False, "max_loops": 5}   # v1 defaults (run_jigshape --search)


def _flip(D: np.ndarray, A: np.ndarray, R: int, C: int, h: bool, v: bool):
    """Mirror the puzzle: h = left-right, v = top-bottom. Pieces keep their ids; only the
    roles of the sides swap, so costs transpose and allowed cells are mirrored."""
    D2 = D.copy()
    if h:
        D2[0] = D2[0].T
    if v:
        D2[1] = D2[1].T
    cells = np.arange(R * C).reshape(R, C)
    if h:
        cells = cells[:, ::-1]
    if v:
        cells = cells[::-1, :]
    return D2, A[cells.ravel()]


def beam_corners(D: np.ndarray, A: np.ndarray, R: int, C: int, width: int) -> np.ndarray:
    """Beam search started from each of the 4 corners; keep the cheapest valid answer."""
    from .refine import grid_cost
    Ds = np.where(np.isfinite(D), D, 1e12)
    best, best_c = None, np.inf
    for h in (False, True):
        for v in (False, True):
            D2, A2 = _flip(D, A, R, C, h, v)
            g = beam_solve(D2, A2, R, width, cols=C)
            if h:
                g = g[:, ::-1]
            if v:
                g = g[::-1, :]
            c = grid_cost(Ds, g, A)
            if c < best_c:
                best, best_c = g, c
    return best


def cp_exact_min(p: Parsed, D: np.ndarray, allowed: np.ndarray, hint: np.ndarray,
                 time_limit: float = 60.0, k_list=(10, 30)) -> np.ndarray | None:
    """Exact CP-SAT that MINIMISES total seam cost (the score answers are judged by), over
    each piece's top-K candidates; K widened only if the model has no solution."""
    from .exact import exact_min, int_costs        # same code as the E04a diagnostic
    Q = int_costs(D)
    for K in k_list:
        g, _, status = exact_min(p, Q, allowed, K, hint, time_limit)
        if status != "INFEASIBLE":
            return g
    return None


def solve(p: Parsed, width: int = 500, repair: bool = True, max_loops: int | None = None,
          cp_threshold: float = 0.8, cp_time: float = 30.0, cost_fn=None) -> np.ndarray:
    """Beam search with hard shape rules, then (optionally) the repair loop from the
    square-piece solver: slide trusted chunks + single swaps, never breaking shape rules.
    SEARCH switches (v2 fixes): exact_cp = low-confidence puzzles go to an exact min-total-
    cost CP instead of the top-2 bonus CP; corners = beam from all 4 corners; max_loops."""
    from .refine import chunk_repair, grid_cost, swap_refine
    from .scoring import best_buddies
    max_loops = max_loops or SEARCH["max_loops"]
    D = pair_costs_shaped(p)
    if cost_fn is not None:              # e.g. the learned edge score
        D = cost_fn(p, D)
    A = allowed_positions(p)
    R, C = grid_rc(p)
    g = beam_corners(D, A, R, C, width) if SEARCH["corners"] else beam_solve(D, A, R, width, cols=C)
    Ds = np.where(np.isfinite(D), D, 1e12)
    cost = grid_cost(Ds, g, A)
    if cost >= 1e12:                       # beam broke a shape rule: ask the exact solver
        exact = cp_solve(p, A, hint=g)
        if exact is not None:
            g, cost = exact, grid_cost(Ds, exact, A)
    bb = best_buddies(D)
    # low confidence -> colour-aware exact search; keep whichever answer is cheaper
    if cp_threshold and buddy_fraction(bb, g) < cp_threshold:
        if SEARCH["exact_cp"]:
            alt = cp_exact_min(p, D, A, g, time_limit=max(cp_time, 60.0))
        else:
            alt = cp_solve_colour(p, D, A, hint=g, time_limit=cp_time)
        if alt is not None and grid_cost(Ds, alt, A) < cost:
            g, cost = alt, grid_cost(Ds, alt, A)
    if not repair:
        return g
    for _ in range(max_loops):
        g = chunk_repair(D, g, bb, allowed=A)
        g = swap_refine(D, g, allowed=A)
        new = grid_cost(Ds, g, A)
        if new >= cost - 1e-9:
            break
        cost = new
    return g


# ---------------------------------------------------------------- I/O + metrics
def load_gt(d: str | Path) -> dict:
    return json.loads((Path(d) / "ground_truth.json").read_text())


def to_json(grid: np.ndarray) -> dict:
    """Competition output format: {"piece_id": [row, col]}."""
    n = grid.shape[0]
    return {str(int(grid[r, c])): [r, c] for r in range(n) for c in range(n)}


def evaluate_jigshape(grid: np.ndarray, gt: dict, edges: np.ndarray | None = None) -> dict:
    n = gt["grid_size"]
    true = np.empty((n, n), int)
    for pid, (r, c) in gt["id_to_position"].items():
        true[r, c] = int(pid)
    pos = {int(pid): tuple(rc) for pid, rc in gt["id_to_position"].items()}
    pa = float((grid == true).mean())
    # adjacency: fraction of TRUE neighbour pairs that are neighbours (same direction) in ours
    ours = {int(grid[r, c]): (r, c) for r in range(n) for c in range(n)}
    pairs = hits = 0
    for r in range(n):
        for c in range(n):
            a = true[r, c]
            for dr, dc in ((0, 1), (1, 0)):
                if r + dr < n and c + dc < n:
                    b = true[r + dr, c + dc]
                    pairs += 1
                    ra, ca = ours[a]
                    hits += ours[b] == (ra + dr, ca + dc)
    # shape compatibility of our placement, using the TRUE edge types
    sig = {int(k): [CODE[v[s]] for s in SIDES] for k, v in gt["edge_signatures"].items()}
    comp = tot = 0
    for r in range(n):
        for c in range(n):
            for dr, dc, s1, s2 in ((0, 1, 1, 3), (1, 0, 2, 0)):
                if r + dr < n and c + dc < n:
                    e1, e2 = sig[int(grid[r, c])][s1], sig[int(grid[r + dr, c + dc])][s2]
                    tot += 1
                    comp += {e1, e2} == {TAB, BLANK}
    out = {"exact": float(pa == 1.0), "per_piece": pa, "adjacency": hits / pairs,
           "shape_compat": comp / tot}
    if edges is not None:
        true_e = np.array([sig[i] for i in range(n * n)])
        out["shape_read_acc"] = float((true_e == edges).mean())
    return out


# ---------------------------------------------------------------- exact shape solver
def cp_solve(p: Parsed, allowed: np.ndarray, hint: np.ndarray | None = None,
             time_limit: float = 20.0, workers: int = 8) -> np.ndarray | None:
    """OR-Tools CP-SAT: find an arrangement where EVERY shape rule holds.

    Variables: X[c] = piece in cell c; E[c][s] = edge type on side s of that cell.
    Rules: all pieces different; a table ties each piece to its (possible) edge types;
    neighbouring edges must be tab+blank (TAB=1, BLANK=2, so they must sum to 3);
    flat edges only on the border (via `allowed`).
    Goal: agree with `hint` (the colour-based beam answer) in as many cells as possible.
    Returns None if no solution was found in time.
    """
    from ortools.sat.python import cp_model
    R, C = grid_rc(p)
    N = R * C
    M = p.masks if p.masks is not None else (1 << p.edges).astype(np.int8)
    options = [[[code for code in (FLAT, TAB, BLANK) if M[i, s] & (1 << code)] for s in range(4)]
               for i in range(N)]
    m = cp_model.CpModel()
    X, E = [], []
    for c in range(N):
        cand = [int(i) for i in np.flatnonzero(allowed[c])]
        x = m.NewIntVarFromDomain(cp_model.Domain.FromValues(cand), f"x{c}")
        e = [m.NewIntVar(0, 2, f"e{c}_{s}") for s in range(4)]
        tuples = [(i, a, b, cc, d) for i in cand
                  for a in options[i][0] for b in options[i][1]
                  for cc in options[i][2] for d in options[i][3]]
        m.AddAllowedAssignments([x, *e], tuples)
        X.append(x); E.append(e)
    m.AddAllDifferent(X)
    for c in range(N):
        r, col = divmod(c, C)
        if col < C - 1:
            m.Add(E[c][1] + E[c + 1][3] == 3)
        if r < R - 1:
            m.Add(E[c][2] + E[c + C][0] == 3)
    if hint is not None:
        same = []
        for c in range(N):
            h = int(hint.ravel()[c])
            m.AddHint(X[c], h)
            if allowed[c, h]:
                b = m.NewBoolVar(f"s{c}")
                m.Add(X[c] == h).OnlyEnforceIf(b)
                m.Add(X[c] != h).OnlyEnforceIf(b.Not())
                same.append(b)
        m.Maximize(sum(same))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    status = solver.Solve(m)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    return np.array([solver.Value(x) for x in X]).reshape(R, C)


def cp_solve_colour(p: Parsed, D: np.ndarray, allowed: np.ndarray, hint: np.ndarray | None = None,
                    top_k: int = 2, time_limit: float = 30.0, workers: int = 8) -> np.ndarray | None:
    """CP-SAT with hard shape rules AND a colour objective.

    For each piece we take its top_k most likely right / below neighbours by colour and
    reward the solver for every such pair it places side by side (best buddies count
    double, weights grow with confidence). Positions are tracked as row[i], col[i] so
    each preferred pair needs only one extra boolean.
    """
    from ortools.sat.python import cp_model
    from .scoring import best_buddies, normalise
    R, C = grid_rc(p)
    N = R * C
    M = p.masks if p.masks is not None else (1 << p.edges).astype(np.int8)
    m = cp_model.CpModel()
    x = {}
    for c in range(N):
        for i in np.flatnonzero(allowed[c]):
            x[c, int(i)] = m.NewBoolVar("")
    for c in range(N):
        m.AddExactlyOne([x[c, i] for i in range(N) if (c, i) in x])
    for i in range(N):
        m.AddExactlyOne([x[c, i] for c in range(N) if (c, i) in x])
    # edge variables: tab[c][s] = 1 if the piece in cell c has a tab on side s
    tab = [[m.NewBoolVar("") for _ in range(4)] for _ in range(N)]
    for (c, i), v in x.items():
        for s in range(4):
            if M[i, s] == 2:            # certainly a tab
                m.Add(tab[c][s] == 1).OnlyEnforceIf(v)
            elif M[i, s] == 4:          # certainly a blank
                m.Add(tab[c][s] == 0).OnlyEnforceIf(v)
    for c in range(N):
        r, col = divmod(c, C)
        if col < C - 1:
            m.Add(tab[c][1] + tab[c + 1][3] == 1)      # exactly one tab across the seam
        if r < R - 1:
            m.Add(tab[c][2] + tab[c + C][0] == 1)
    # positions of each piece
    row = [m.NewIntVar(0, R - 1, "") for _ in range(N)]
    col = [m.NewIntVar(0, C - 1, "") for _ in range(N)]
    for i in range(N):
        m.Add(row[i] == sum((c // C) * x[c, i] for c in range(N) if (c, i) in x))
        m.Add(col[i] == sum((c % C) * x[c, i] for c in range(N) if (c, i) in x))
    # colour preferences
    Dn = normalise(D)
    bb = best_buddies(D)
    terms = []
    for d, (dr, dc) in enumerate(((0, 1), (1, 0))):
        for i in range(N):
            order = np.argsort(Dn[d, i])[:top_k]
            for j in order:
                j = int(j)
                if not np.isfinite(D[d, i, j]):
                    continue
                w = int(round(100 * max(0.0, 1.5 - Dn[d, i, j]))) + (100 if bb[d, i, j] else 0)
                if w <= 0:
                    continue
                z = m.NewBoolVar("")
                m.Add(row[j] == row[i] + dr).OnlyEnforceIf(z)
                m.Add(col[j] == col[i] + dc).OnlyEnforceIf(z)
                terms.append(w * z)
    m.Maximize(sum(terms))
    if hint is not None:
        for c in range(N):
            h = int(hint.ravel()[c])
            if (c, h) in x:
                m.AddHint(x[c, h], 1)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    status = solver.Solve(m)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    g = np.zeros(N, int)
    for (c, i), v in x.items():
        if solver.Value(v):
            g[c] = i
    return g.reshape(R, C)

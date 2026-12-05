"""Build 'fill the hole' questions for a VLM from a solved JigShape puzzle.

We only ask where the solver is unsure: a cell where another piece with exactly the
same edge shapes fits (almost) as well by colour. Candidates are restricted to
same-shape pieces, so whatever the VLM picks, swapping can never break a shape rule.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from .jigshape import Parsed
from .refine import _cost_at

HOLE_GREY = (128, 128, 128)


def doubtful_cells(p: Parsed, D: np.ndarray, A: np.ndarray, grid: np.ndarray,
                   ratio: float = 1.15, max_q: int = 8) -> list[tuple[int, list[int], float]]:
    """Returns [(cell, candidate pieces incl. current, closeness)] for unsure cells.
    closeness = best alternative cost / current cost (>= ~1 means a near-tie)."""
    Ds = np.where(np.isfinite(D), D, 1e12)
    t = _cost_at(Ds, grid, A)
    flat = grid.ravel()
    sig = [tuple(p.masks[i]) if p.masks is not None else tuple(p.edges[i]) for i in range(len(flat))]
    out = []
    for x, a in enumerate(flat):
        same = [b for b in range(len(flat)) if b != a and sig[b] == sig[a] and A[x, b]]
        if not same:
            continue
        costs = t[x, same]
        order = np.argsort(costs)[:3]
        best_alt = costs[order[0]]
        cur = t[x, a]
        close = 1.0 if cur <= 1e-9 and best_alt <= 1e-9 else best_alt / max(cur, 1e-9)
        if close < ratio:                       # an alternative is within ratio of the current fit
            out.append((x, [int(a)] + [int(same[k]) for k in order], float(close)))
    out.sort(key=lambda z: z[2])
    return out[:max_q]


def _png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def render_question(p: Parsed, grid: np.ndarray, cell: int, cands: list[int],
                    rng: np.random.Generator, radius: int = 2) -> tuple[bytes, bytes, list[int]]:
    """Context image (hole in red frame) + labelled candidate strip. Candidate order is shuffled."""
    n, S = p.n, p.S
    r, c = divmod(cell, n)
    r0, r1, c0, c1 = max(r - radius, 0), min(r + radius + 1, n), max(c - radius, 0), min(c + radius + 1, n)
    ctx = np.full(((r1 - r0) * S, (c1 - c0) * S, 3), 240, np.uint8)
    for rr in range(r0, r1):
        for cc in range(c0, c1):
            tile = (np.full((S, S, 3), HOLE_GREY, np.uint8) if (rr, cc) == (r, c)
                    else p.bodies[grid[rr, cc]])
            ctx[(rr - r0) * S:(rr - r0 + 1) * S, (cc - c0) * S:(cc - c0 + 1) * S] = tile
    im = Image.fromarray(ctx)
    d = ImageDraw.Draw(im)
    hy, hx = (r - r0) * S, (c - c0) * S
    d.rectangle([hx, hy, hx + S - 1, hy + S - 1], outline=(255, 0, 0), width=4)
    order = list(cands)
    rng.shuffle(order)
    gap, top = 16, 28
    strip = Image.new("RGB", (len(order) * (S + gap) + gap, S + top + gap), "white")
    ds = ImageDraw.Draw(strip)
    for k, pid in enumerate(order):
        x = gap + k * (S + gap)
        strip.paste(Image.fromarray(p.bodies[pid]), (x, top))
        ds.text((x + S // 2 - 4, 6), "ABCD"[k], fill=(0, 0, 0))
    return _png(im), _png(strip), order

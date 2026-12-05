"""Format-independent layout reader (replaces the JigShape-specific `parse_layout`).

Relies only on properties of ANY jigsaw layout, not on JigShape's exact numbers:
  1. background = median colour of the image border, matched with a noise-adaptive
     tolerance (not exact equality)  -> survives JPEG, noise, other background colours;
  2. pieces = the rows*cols largest connected foreground blobs, with enclosed holes
     filled (pale photo areas inside a piece are not blanks; real blanks touch the outside);
  3. body square = most common leftmost/rightmost/top/bottom pixel of each blob
     (tabs and blanks cover < half of every edge)  -> any piece size, spacing, scale;
  4. every piece resampled to an internal 128 px body;
  5. edges classified along the WHOLE edge (off-centre tabs) and checked against the
     puzzle's own typical tab size; inconsistent ones are marked "not sure";
  6. IDs assumed in reading order of the display (as in JigShape) -- logged in `notes`,
     because printed labels are not read yet (no OCR engine installed).

`solve_any` wraps the solver with never-crash fallbacks.

Known assumptions (and how they fail):
  * pieces do not touch each other in the layout (merged blobs -> fewer than N pieces -> fallback);
  * the background is one roughly uniform colour (textured backgrounds -> wrong mask);
  * no rotation; tabs/blanks cover less than half of each edge;
  * display order == ID order (see 6).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .jigshape import BLANK, FLAT, TAB, Parsed

S_INT = 128          # internal body size


def _mode_edge(vals: np.ndarray) -> float:
    """Most common value (the straight part of an edge), refined by averaging +-2 px around it."""
    vals = np.asarray(vals)
    vals = vals[vals >= 0]
    if len(vals) == 0:
        return np.nan
    v, c = np.unique(vals, return_counts=True)
    m = v[np.argmax(c)]
    near = vals[np.abs(vals - m) <= 2]
    return float(np.median(near))


def _background(im: np.ndarray, border: int = 4):
    b = np.concatenate([im[:border].reshape(-1, 3), im[-border:].reshape(-1, 3),
                        im[:, :border].reshape(-1, 3), im[:, -border:].reshape(-1, 3)])
    bg = np.median(b, axis=0)
    d = np.linalg.norm(b - bg, axis=1)
    noise = float(np.percentile(d, 99.5))          # how far genuine background pixels stray
    return bg, noise


def _foreground(im: np.ndarray):
    bg, noise = _background(im)
    dist = np.linalg.norm(im - bg, axis=2)
    tol = max(14.0, noise + 4.0)
    fg = dist > tol
    fg = ndimage.binary_opening(fg, structure=np.ones((3, 3)))     # speckles, thin label links
    return fg, bg, tol


def _split_pieces(fg: np.ndarray, N: int, notes: list):
    """Label the N piece blobs. Blurred/compressed layouts can bridge the gap between two
    pieces (e.g. touching tab tips), so if the N largest blobs aren't all piece-sized,
    erode the mask a little, label the cores, then grow each core back over its own pixels."""
    for e in (0, 2, 3, 4, 6, 8):
        if e:
            core = ndimage.binary_erosion(fg, structure=np.ones((3, 3)), iterations=e)
            lab0, n0 = ndimage.label(core)
            # every foreground pixel takes the label of the nearest core pixel
            _, (iy, ix) = ndimage.distance_transform_edt(lab0 == 0, return_indices=True)
            lab = np.where(fg, lab0[iy, ix], 0)
            nlab = n0
        else:
            lab, nlab = ndimage.label(fg)
        if nlab < N:
            continue
        areas = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1))
        order = np.argsort(-areas)[:N] + 1
        a = areas[order - 1]
        if a.min() > 0.4 * np.median(a) and a.max() < 1.6 * np.median(a):
            if e:
                notes.append(f"pieces were touching; separated them (erosion {e})")
            return lab, nlab, areas, order
    raise ValueError(f"could not find {N} piece-sized blobs")


def _edge_profiles(mask: np.ndarray, m: int, S: int):
    """For each side (top,right,bottom,left) and each position u along the edge:
    out[u] = how far the piece sticks OUT beyond the edge, inn[u] = how deep a hole goes IN."""
    body = slice(m, m + S)
    views = [
        (mask[:m][::-1, body].T, mask[m:m + S, body].T),                    # top
        (mask[body, m + S:], mask[body, m:m + S][:, ::-1]),                 # right
        (mask[m + S:, body].T, mask[m:m + S, body][::-1].T),                # bottom
        (mask[body, :m][:, ::-1], mask[body, m:m + S]),                     # left
    ]
    res = []
    for outside, inside in views:
        # consecutive foreground run from the edge outward / background run from the edge inward
        out = np.argmin(np.concatenate([outside, np.zeros((S, 1), bool)], 1), axis=1)
        inn = np.argmin(np.concatenate([~inside, np.zeros((S, 1), bool)], 1), axis=1)
        res.append((out, inn))
    return res


def _runs_over(x: np.ndarray, thr: float) -> tuple[int, float]:
    """Longest contiguous run where x > thr, and the max of x."""
    on = x > thr
    best = cur = 0
    for v in on:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best, float(x.max()) if len(x) else 0.0


def parse_any(path: str | Path, rows: int, cols: int) -> Parsed:
    notes: list[str] = []
    im = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    fg, bg, tol = _foreground(im)
    N = rows * cols
    lab, nlab, areas, order = _split_pieces(fg, N, notes)
    objs = ndimage.find_objects(lab)

    # body square of each blob from its straight edges
    boxes = []
    for k in order:
        sl = objs[k - 1]
        msk = ndimage.binary_fill_holes(lab[sl] == k)
        H, W = msk.shape
        ys, xs = np.arange(H), np.arange(W)
        left = np.where(msk.any(1), msk.argmax(1), -1)
        right = np.where(msk.any(1), W - 1 - msk[:, ::-1].argmax(1), -1)
        top = np.where(msk.any(0), msk.argmax(0), -1)
        bot = np.where(msk.any(0), H - 1 - msk[::-1].argmax(0), -1)
        x0, x1 = _mode_edge(left), _mode_edge(right)
        y0, y1 = _mode_edge(top), _mode_edge(bot)
        boxes.append((k, sl[0].start + y0, sl[1].start + x0, sl[0].start + y1, sl[1].start + x1))
    sizes = np.array([((b[3] - b[1]) + (b[4] - b[2])) / 2 + 1 for b in boxes])
    S_src = float(np.median(sizes))
    if np.max(np.abs(sizes - S_src)) > 0.15 * S_src:
        notes.append("piece body sizes vary by >15% (body detection may be off)")

    # display reading order: group by row (centre y), then left to right
    cy = np.array([(b[1] + b[3]) / 2 for b in boxes]); cx = np.array([(b[2] + b[4]) / 2 for b in boxes])
    idx = np.argsort(cy)
    groups, cur = [], [idx[0]]
    for a, b in zip(idx[:-1], idx[1:]):
        if cy[b] - cy[a] > 0.5 * S_src:
            groups.append(cur); cur = []
        cur.append(b)
    groups.append(cur)
    reading = [i for g in groups for i in sorted(g, key=lambda j: cx[j])]
    notes.append("IDs assumed to follow display reading order (labels not read)")

    # resample every piece to the internal size; margin big enough for tabs
    f = S_INT / S_src
    mg_src = int(np.ceil(0.45 * S_src))
    m = int(np.ceil(mg_src * f))
    side = S_INT + 2 * m
    Himg, Wimg = fg.shape
    full = np.zeros((N, side, side, 3), np.uint8)
    full_fg = np.zeros((N, side, side), bool)
    for pid, bi in enumerate(reading):
        k, y0, x0, y1, x1 = boxes[bi]
        # crop window in source pixels, centred on the body, padded with background
        sy0, sx0 = int(round(y0)) - mg_src, int(round(x0)) - mg_src
        span = int(round(S_src)) + 2 * mg_src
        crop = np.empty((span, span, 3), np.float32); crop[:] = bg
        cmask = np.zeros((span, span), bool)
        ya, xa = max(sy0, 0), max(sx0, 0)
        yb, xb = min(sy0 + span, Himg), min(sx0 + span, Wimg)
        crop[ya - sy0:yb - sy0, xa - sx0:xb - sx0] = im[ya:yb, xa:xb]
        own = ndimage.binary_fill_holes(lab[ya:yb, xa:xb] == k)
        cmask[ya - sy0:yb - sy0, xa - sx0:xb - sx0] = own
        crop[~cmask] = bg                                   # hide neighbours / labels
        full[pid] = np.asarray(Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)).resize((side, side), Image.BICUBIC))
        full_fg[pid] = np.asarray(Image.fromarray((cmask * 255).astype(np.uint8)).resize((side, side), Image.BILINEAR)) > 127

    # edge shapes: profiles along whole edges, then check against the puzzle's typical tab
    prof = [_edge_profiles(full_fg[i], m, S_INT) for i in range(N)]
    out_max = np.array([[o.max() for o, _ in prof[i]] for i in range(N)], float)
    in_max = np.array([[n_.max() for _, n_ in prof[i]] for i in range(N)], float)
    cand = out_max[out_max > 0.1 * S_INT]
    td = float(np.median(cand)) if len(cand) else 0.2 * S_INT
    tabw = []
    for i in range(N):
        for s in range(4):
            o, _ = prof[i][s]
            if out_max[i, s] > 0.6 * td:
                tabw.append(_runs_over(o, 0.25 * td)[0])
    tw = float(np.median(tabw)) if tabw else 0.35 * S_INT

    edges = np.zeros((N, 4), np.int8)
    masks = np.zeros((N, 4), np.int8)
    for i in range(N):
        for s in range(4):
            o, n_ = prof[i][s]
            orun, omax = _runs_over(o, 0.25 * td)
            irun, imax = _runs_over(n_, 0.25 * td)
            tab_like = omax > 0.4 * td and orun > 0.12 * S_INT
            blank_like = imax > 0.4 * td and irun > 0.12 * S_INT
            ok_t = abs(orun - tw) < 0.4 * tw and abs(omax - td) < 0.4 * td
            ok_b = abs(irun - tw) < 0.4 * tw and abs(imax - td) < 0.45 * td
            if tab_like and not blank_like:
                edges[i, s], masks[i, s] = TAB, (2 if ok_t else 1 | 2)
            elif blank_like and not tab_like:
                edges[i, s], masks[i, s] = BLANK, (4 if ok_b else 1 | 2 | 4)
            elif tab_like and blank_like:
                edges[i, s], masks[i, s] = (TAB, 2 | 4) if omax >= imax else (BLANK, 2 | 4)
            else:
                edges[i, s], masks[i, s] = FLAT, 1
    n_flat = int((edges == FLAT).sum())
    if n_flat != 2 * (rows + cols):
        notes.append(f"read {n_flat} flat edges, expected {2 * (rows + cols)}")

    bodies = full[:, m:m + S_INT, m:m + S_INT].copy()
    valid = full_fg[:, m:m + S_INT, m:m + S_INT].copy()
    return Parsed(n=max(rows, cols), bodies=bodies, valid=valid, edges=edges, S=S_INT,
                  masks=masks, full=full, full_fg=full_fg, margin=m, rows=rows, cols=cols,
                  notes=notes)


def solve_any(p: Parsed, **kw) -> np.ndarray:
    """Solver with never-crash fallbacks; always returns a valid rows x cols permutation."""
    from .jigshape import grid_rc, solve
    R, C = grid_rc(p)
    try:
        return solve(p, **kw)
    except Exception as e:                       # shape reading inconsistent -> drop shape rules
        (p.notes or []).append(f"solve failed ({type(e).__name__}); retrying without shape rules")
    try:
        loose = Parsed(**{**p.__dict__, "masks": np.full_like(p.masks, 1 | 2 | 4)})
        return solve(loose, cp_threshold=0, **{k: v for k, v in kw.items() if k != "cp_threshold"})
    except Exception:
        (p.notes or []).append("fallback solve failed; returning reading order")
        return np.arange(R * C).reshape(R, C)


def read_and_solve(path: str | Path, rows: int, cols: int, **kw):
    """Top-level never-crash entry point: robust reader -> old reader -> identity order."""
    try:
        p = parse_any(path, rows, cols)
    except Exception as e:
        if rows == cols:
            try:
                from .jigshape import parse_layout
                p = parse_layout(path, rows)
                p.notes = [f"robust reader failed ({e}); used JigShape-specific reader"]
            except Exception:
                return None, np.arange(rows * cols).reshape(rows, cols)
        else:
            return None, np.arange(rows * cols).reshape(rows, cols)
    return p, solve_any(p, **kw)

"""Find and crop the printed piece-ID labels of a layout image, make one strip per display row,
enforce that the read IDs are a permutation of 0..N-1, and re-index a parsed puzzle by printed ID.

Everything here is generic: the label is whatever 'ink' (pixels unlike the background that do not
belong to any piece) sits in a band just below (or above) the piece's FULL extent (tabs included);
no renderer offsets are hard-coded. Piece order = display reading order, identical to
robust_reader.parse_any (same helper calls), so index i here is piece i of the Parsed object.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .robust_reader import _background, _foreground, _mode_edge, _split_pieces


def find_pieces(path_or_img, rows: int, cols: int) -> dict:
    """Piece boxes in display reading order (same order as parse_any), plus background info."""
    im = np.asarray(Image.open(path_or_img).convert("RGB") if not isinstance(path_or_img, np.ndarray)
                    else path_or_img).astype(np.float32)
    fg, bg, tol = _foreground(im)
    N = rows * cols
    notes: list = []
    lab, nlab, areas, order = _split_pieces(fg, N, notes)
    objs = ndimage.find_objects(lab)
    # labels printed close to a piece can be swallowed by it when touching pieces were split by erosion;
    # an opening wider than a text stroke (but far narrower than a tab) gives the piece's own pixels
    core = ndimage.binary_opening(np.isin(lab, order), structure=np.ones((7, 7)))
    core_lab = np.where(core, lab, 0)
    cobjs = ndimage.find_objects(core_lab)
    boxes, extents = [], []
    for k in order:
        sl = objs[k - 1]
        msk = ndimage.binary_fill_holes(lab[sl] == k)
        H, W = msk.shape
        left = np.where(msk.any(1), msk.argmax(1), -1)
        right = np.where(msk.any(1), W - 1 - msk[:, ::-1].argmax(1), -1)
        top = np.where(msk.any(0), msk.argmax(0), -1)
        bot = np.where(msk.any(0), H - 1 - msk[::-1].argmax(0), -1)
        x0, x1 = _mode_edge(left), _mode_edge(right)
        y0, y1 = _mode_edge(top), _mode_edge(bot)
        boxes.append((k, sl[0].start + y0, sl[1].start + x0, sl[0].start + y1, sl[1].start + x1))
        cs = cobjs[k - 1] if cobjs[k - 1] is not None else sl
        extents.append((cs[0].start, cs[0].stop, cs[1].start, cs[1].stop))   # full extent incl. tabs
    sizes = np.array([((b[3] - b[1]) + (b[4] - b[2])) / 2 + 1 for b in boxes])
    S_src = float(np.median(sizes))
    cy = np.array([(b[1] + b[3]) / 2 for b in boxes]); cx = np.array([(b[2] + b[4]) / 2 for b in boxes])
    idx = np.argsort(cy)
    groups, cur = [], [idx[0]]
    for a, b in zip(idx[:-1], idx[1:]):
        if cy[b] - cy[a] > 0.5 * S_src:
            groups.append(cur); cur = []
        cur.append(b)
    groups.append(cur)
    reading = [i for g in groups for i in sorted(g, key=lambda j: cx[j])]
    return dict(order=order, im=im, fg=fg, bg=bg, tol=tol, lab=core_lab, boxes=[boxes[i] for i in reading],
                extents=[extents[i] for i in reading], S=S_src, rows=rows, cols=cols)


def _crop_one(info: dict, i: int, side: str, piece_mask: np.ndarray):
    """Normalised dark-on-white crop of piece i's label, plus the amount of ink found."""
    im, bg, tol, S = info["im"], info["bg"], info["tol"], info["S"]
    H, W = im.shape[:2]
    k, y0, x0, y1, x1 = info["boxes"][i]
    ey0, ey1, _, _ = info["extents"][i]
    cx = (x0 + x1) / 2
    xa, xb = int(max(cx - 0.5 * S, 0)), int(min(cx + 0.5 * S, W))
    if side == "below":
        ya, yb = int(ey1) + 1, int(min(ey1 + 0.5 * S, H))
    else:
        ya, yb = int(max(ey0 - 0.5 * S, 0)), int(ey0) - 1
    if yb - ya < 4 or xb - xa < 4:
        return None, 0
    dist = np.linalg.norm(im[ya:yb, xa:xb] - bg, axis=2)
    ink = (dist > tol) & ~piece_mask[ya:yb, xa:xb]
    comp, n = ndimage.label(ndimage.binary_dilation(ink, np.ones((3, 5))))
    if n == 0:
        return None, 0
    keep = np.zeros(n + 1, bool)
    for c, sl in enumerate(ndimage.find_objects(comp), 1):
        area = int(((comp[sl] == c) & ink[sl]).sum())
        mid = (sl[1].start + sl[1].stop) / 2 + xa
        if area >= 6 and abs(mid - cx) < 0.4 * S:
            keep[c] = True
    ink2 = keep[comp] & ink
    if not ink2.any():
        return None, 0
    ys, xs = np.where(ink2)
    p = 4
    b0, b1 = max(ys.min() - p, 0), min(ys.max() + p + 1, dist.shape[0])
    c0, c1 = max(xs.min() - p, 0), min(xs.max() + p + 1, dist.shape[1])
    d = dist[b0:b1, c0:c1].copy()
    d[piece_mask[ya:yb, xa:xb][b0:b1, c0:c1]] = 0
    top = max(np.percentile(d[ink2[b0:b1, c0:c1]], 90), 1.0)
    g = 255 - 255 * np.clip(d / top, 0, 1)                 # ink -> black, background -> white
    return g.astype(np.uint8), int(ink2.sum())


def label_crops(info: dict):
    """Returns (crops, side): crops[i] is a uint8 grayscale image (dark text on white) or None."""
    piece_mask = ndimage.binary_dilation(np.isin(info["lab"], info["order"]), iterations=2)
    N = len(info["boxes"])
    best = None
    for side in ("below", "above"):
        res = [_crop_one(info, i, side, piece_mask) for i in range(N)]
        found = sum(c is not None for c, _ in res)
        if best is None or found > best[0]:
            best = (found, side, [c for c, _ in res])
        if found >= 0.9 * N:
            break
    return best[2], best[1]


def _fit(g: np.ndarray, h: int, maxw: int) -> Image.Image:
    im = Image.fromarray(g)
    w = max(8, int(round(im.width * h / im.height)))
    return im.resize((min(w, maxw), h), Image.BICUBIC)


def make_strips(crops: list, rows: int, cols: int, h: int = 64, gap: int = 28):
    """One strip image per display row: crops side by side, light-grey separator lines between."""
    strips = []
    for r in range(rows):
        items = [(_fit(c, h, 160) if c is not None else Image.new("L", (40, h), 255))
                 for c in crops[r * cols:(r + 1) * cols]]
        W = sum(i.width for i in items) + gap * (len(items) + 1)
        s = Image.new("L", (W, h + 16), 255)
        d = ImageDraw.Draw(s)
        x = gap
        d.line([(gap // 2, 0), (gap // 2, h + 16)], fill=150, width=2)
        for it in items:
            s.paste(it, (x, 8)); x += it.width
            d.line([(x + gap // 2, 0), (x + gap // 2, h + 16)], fill=150, width=2)
            x += gap
        strips.append(s.convert("RGB"))
    return strips


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def make_consistent(reads: list, confs: list):
    """reads[i]: digit string ('' if unreadable); confs[i] in [0,1]. Returns (ids, flag).
    IDs must be exactly {0..N-1}: Hungarian assignment, cost = digit-string edit distance weighted by
    confidence (an exact match costs 0). flag: 'ok' (already a permutation, unchanged),
    'repaired' (Hungarian changed something), 'fallback' (hopeless -> reading order)."""
    N = len(reads)
    direct = [int(r) if r.isdigit() else -1 for r in reads]
    if sorted(direct) == list(range(N)):
        return direct, "ok"
    cost = np.zeros((N, N))
    for i, r in enumerate(reads):
        w = 0.5 + float(confs[i])
        for j in range(N):
            cost[i, j] = (len(str(j)) + 1 if not r else lev(r, str(j))) * w
    ri, ci = linear_sum_assignment(cost)
    ids = [int(c) for c in ci]
    bad = sum(lev(reads[i], str(ids[i])) >= max(2, len(str(ids[i]))) for i in range(N))
    if bad > 0.3 * N:
        return list(range(N)), "fallback"
    return ids, "repaired"


def reindex(p, ids):
    """Return a copy of Parsed `p` whose piece index == printed ID (ids[i] = printed ID of piece i)."""
    from .jigshape import Parsed
    ids = np.asarray(ids)
    assert sorted(ids.tolist()) == list(range(len(ids)))
    order = np.argsort(ids)                         # new index k <- old piece i with ids[i] == k
    kw = dict(p.__dict__)
    for f in ("bodies", "valid", "edges", "masks", "full", "full_fg"):
        if kw.get(f) is not None:
            kw[f] = kw[f][order]
    kw["notes"] = list(p.notes or []) + ["IDs re-indexed from printed labels"]
    return Parsed(**kw)

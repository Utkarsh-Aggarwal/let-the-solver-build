"""Render JigShape-style puzzles from ANY photo, with knobs for stress tests.

Geometry copied from measurements of real JigShape layouts (validation split):
  * piece body S x S (128 px), tab = circle of radius tab_width/2 whose centre sits
    (tab_depth - radius) beyond the edge; a blank is the same circle cut into the
    neighbour. Tab pixels come from the neighbouring cell of the photo.
  * display pitch = S + 2*tab_depth + 12, layout width = cols * pitch + 12,
    body offset inside a display cell = (pitch - S) / 2, background (240,240,240),
    piece IDs printed below each piece, pieces shown in ID order.
Defaults reproduce that format; every knob lets a stress test break one assumption.

Output: (PIL image, ground_truth dict in the JigShape format).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TAB_BY_GRID = {4: (19, 38), 8: (25, 44), 12: (30, 51), 16: (35, 56)}   # (depth, width)


@dataclass
class RenderConfig:
    rows: int = 4
    cols: int = 4
    S: int = 128                      # piece body size in px
    tab_depth: int | None = None      # None -> JigShape value for this grid size
    tab_width: int | None = None
    tab_offset: float = 0.0           # max random shift of the tab centre along the edge, as a fraction of S
    bg: tuple = (240, 240, 240)
    gap: int = 12                     # extra space between display cells
    label: str = "below"              # "below" | "above" | "none"
    label_color: tuple = (51, 51, 51)
    display_order: str = "id"         # "id" (JigShape) | "shuffled" (IDs no longer in reading order)
    jpeg_quality: int | None = None   # None = PNG; otherwise re-encode as JPEG
    noise_sigma: float = 0.0          # Gaussian pixel noise
    blur: float = 0.0                 # Gaussian blur radius
    scale: float = 1.0                # resize the whole layout at the end
    label_scale: float = 1.0          # multiplies the ID label font size (1.0 = JigShape look)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                 # older Pillow
        return ImageFont.load_default()


def render(photo: np.ndarray, cfg: RenderConfig, seed: int = 0):
    rng = np.random.default_rng(seed)
    R, C, S = cfg.rows, cfg.cols, cfg.S
    g = max(R, C)
    d0, w0 = TAB_BY_GRID.get(g, TAB_BY_GRID[min(TAB_BY_GRID, key=lambda k: abs(k - g))])
    td = cfg.tab_depth or d0
    tw = cfg.tab_width or w0
    rad = tw / 2
    m = td                                   # margin around each body that can hold a tab

    # 1) photo -> exactly R*S x C*S, padded with background so edge tabs have pixels
    img = Image.fromarray(photo[..., :3]).convert("RGB")
    W, H = img.size
    tgt = C / R
    if W / H > tgt:
        nw = int(round(H * tgt)); img = img.crop(((W - nw) // 2, 0, (W - nw) // 2 + nw, H))
    else:
        nh = int(round(W / tgt)); img = img.crop((0, (H - nh) // 2, W, (H - nh) // 2 + nh))
    img = np.asarray(img.resize((C * S, R * S), Image.LANCZOS))
    full = np.zeros((R * S + 2 * m, C * S + 2 * m, 3), np.uint8)
    full[m:m + R * S, m:m + C * S] = img

    # 2) edge types: for every internal edge pick who has the tab; random tab position
    # h_tab[r, c] = True -> piece (r,c) has a TAB on its right (neighbour has a blank)
    h_tab = rng.random((R, C - 1)) < 0.5
    v_tab = rng.random((R - 1, C)) < 0.5
    h_off = rng.uniform(-cfg.tab_offset, cfg.tab_offset, (R, C - 1)) * S
    v_off = rng.uniform(-cfg.tab_offset, cfg.tab_offset, (R - 1, C)) * S

    yy, xx = np.mgrid[0:S + 2 * m, 0:S + 2 * m]      # coordinates in a piece crop (body at [m, m+S))

    def circle(cy, cx):
        return (yy - cy) ** 2 + (xx - cx) ** 2 <= rad ** 2

    pieces, masks, sigs = [], [], []
    for r in range(R):
        for c in range(C):
            mask = np.zeros((S + 2 * m, S + 2 * m), bool)
            mask[m:m + S, m:m + S] = True
            sig = {}
            # each side: (exists, piece has tab?, centre offset along edge)
            sides = {
                "top": (r > 0, (not v_tab[r - 1, c]) if r > 0 else None, v_off[r - 1, c] if r > 0 else 0),
                "bottom": (r < R - 1, v_tab[r, c] if r < R - 1 else None, v_off[r, c] if r < R - 1 else 0),
                "left": (c > 0, (not h_tab[r, c - 1]) if c > 0 else None, h_off[r, c - 1] if c > 0 else 0),
                "right": (c < C - 1, h_tab[r, c] if c < C - 1 else None, h_off[r, c] if c < C - 1 else 0),
            }
            for side, (exists, has_tab, off) in sides.items():
                if not exists:
                    sig[side] = "flat"; continue
                k = td - rad                                  # circle centre distance beyond the edge
                mid = m + S / 2 + off
                if side == "top":
                    cy, cx = (m - k, mid) if has_tab else (m + k, mid)
                elif side == "bottom":
                    cy, cx = (m + S + k, mid) if has_tab else (m + S - k, mid)
                elif side == "left":
                    cy, cx = (mid, m - k) if has_tab else (mid, m + k)
                else:
                    cy, cx = (mid, m + S + k) if has_tab else (mid, m + S - k)
                circ = circle(cy, cx)
                if has_tab:
                    mask |= circ; sig[side] = "tab"
                else:
                    mask &= ~circ; sig[side] = "blank"
            crop = full[r * S:r * S + S + 2 * m, c * S:c * S + S + 2 * m]
            pieces.append(crop); masks.append(mask); sigs.append(sig)

    # 3) IDs and display order
    N = R * C
    perm = rng.permutation(N)                 # piece with id k is cell perm[k]
    disp = np.arange(N) if cfg.display_order == "id" else rng.permutation(N)   # display slot of id k
    pitch = S + 2 * td + cfg.gap
    off = (pitch - S) // 2
    Wl, Hl = C * pitch + 12, R * pitch + 12 + 20
    lay = Image.new("RGB", (Wl, Hl), cfg.bg)
    arr = np.asarray(lay).copy()
    for k in range(N):
        cell = int(perm[k]); slot = int(disp[k])
        sr, sc = divmod(slot, C)
        y0, x0 = off + sr * pitch - m, off + sc * pitch - m
        region = arr[y0:y0 + S + 2 * m, x0:x0 + S + 2 * m]
        region[masks[cell]] = pieces[cell][masks[cell]]
    lay = Image.fromarray(arr)
    if cfg.label != "none":
        dr = ImageDraw.Draw(lay)
        font = _font(max(8, int(round(max(10, S // 9) * cfg.label_scale))))
        for k in range(N):
            sr, sc = divmod(int(disp[k]), C)
            x = off + sc * pitch + S // 2
            y = off + sr * pitch + (S + td + 3 if cfg.label == "below" else -td - 18)
            dr.text((x, y), str(k), fill=cfg.label_color, font=font, anchor="mt")

    # 4) degradations
    if cfg.blur > 0:
        lay = lay.filter(ImageFilter.GaussianBlur(cfg.blur))
    if cfg.noise_sigma > 0:
        a = np.asarray(lay).astype(np.float32) + rng.normal(0, cfg.noise_sigma, (Hl, Wl, 3))
        lay = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if cfg.scale != 1.0:
        lay = lay.resize((int(Wl * cfg.scale), int(Hl * cfg.scale)), Image.LANCZOS)
    if cfg.jpeg_quality:
        import io
        buf = io.BytesIO(); lay.save(buf, "JPEG", quality=cfg.jpeg_quality)
        lay = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

    gt = {
        "grid_size": g, "rows": R, "cols": C, "n_pieces": N, "piece_size": S,
        "tab_depth": td, "tab_width": tw,
        "id_to_position": {str(k): [int(perm[k]) // C, int(perm[k]) % C] for k in range(N)},
        "edge_signatures": {str(k): sigs[int(perm[k])] for k in range(N)},
        "display_slot": {str(k): int(disp[k]) for k in range(N)},
        "render_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
    }
    return lay, gt

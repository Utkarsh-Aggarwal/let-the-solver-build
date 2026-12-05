"""Stress test: how does the pipeline hold up when inputs differ from JigShape?

Renders puzzles from many photo domains with one knob changed at a time
(jigsaw/render_jigshape.py), runs reader + solver, and reports per variation:
crash rate, shape-reading accuracy, exact match and per-piece accuracy.
Synthetic data only: never touches the JigShape dev/test splits.

Usage:
    .venv/bin/python stress_test.py                      # default sweep, 4x4 and 8x8
    .venv/bin/python stress_test.py --sizes 4 --photos 4 --only default jpeg75
    .venv/bin/python stress_test.py --reader robust      # once the robust reader exists
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from jigsaw.render_jigshape import RenderConfig, render

SCRATCH = Path("results/stress/layouts")

VARIATIONS = {
    "default": {},
    "bg_white": {"bg": (255, 255, 255)},
    "bg_dark": {"bg": (30, 30, 30), "label_color": (220, 220, 220)},
    "bg_blue": {"bg": (205, 220, 240)},
    "jpeg90": {"jpeg_quality": 90},
    "jpeg75": {"jpeg_quality": 75},
    "jpeg50": {"jpeg_quality": 50},
    "noise3": {"noise_sigma": 3},
    "noise8": {"noise_sigma": 8},
    "blur": {"blur": 0.8},
    "scale0.75": {"scale": 0.75},
    "scale1.5": {"scale": 1.5},
    "piece96": {"S": 96},
    "piece160": {"S": 160},
    "gap30": {"gap": 30},
    "tab_offcentre": {"tab_offset": 0.15},
    "tab_big": {"tab_depth": 34, "tab_width": 60},
    "labels_above": {"label": "above"},
    "labels_none": {"label": "none"},
    "ids_shuffled": {"display_order": "shuffled"},
    "rect_4x6": {"rect": (4, 6)},
    "rect_6x4": {"rect": (6, 4)},
}


def photo_set(k: int) -> dict[str, np.ndarray]:
    """k Kodak photos + one image from each extra domain (textures, documents, dark, synthetic)."""
    from skimage import data
    from jigsaw.images import load_images
    out = dict(list(load_images("data/kodak").items())[:k])
    extra = {"tex_brick": data.brick, "tex_grass": data.grass, "tex_gravel": data.gravel,
             "doc_text": data.text, "doc_page": data.page, "dark_moon": data.moon,
             "synth_colorwheel": data.colorwheel}
    for name, fn in extra.items():
        im = np.asarray(fn())
        if im.ndim == 2:
            im = np.stack([im] * 3, -1)
        out[name] = im[..., :3].astype(np.uint8)
    return out


def score(grid: np.ndarray | None, gt: dict) -> dict:
    R, C = gt["rows"], gt["cols"]
    true = np.empty((R, C), int)
    for pid, (r, c) in gt["id_to_position"].items():
        true[r, c] = int(pid)
    if grid is None or grid.shape != (R, C):
        return {"exact": 0.0, "per_piece": 0.0}
    pp = float((grid == true).mean())
    return {"exact": float(pp == 1.0), "per_piece": pp}


def shape_acc(parsed, gt: dict) -> float:
    from jigsaw.jigshape import CODE, SIDES
    N = gt["n_pieces"]
    if parsed is None or parsed.edges.shape[0] != N:
        return 0.0
    true = np.array([[CODE[gt["edge_signatures"][str(i)][s]] for s in SIDES] for i in range(N)])
    return float((parsed.edges == true).mean())


def run_reader(kind: str, path: Path, gt_hint: dict):
    """Return (parsed, grid). `gt_hint` gives ONLY what a competitor would be told: the grid size."""
    if kind == "current":
        from jigsaw.jigshape import parse_layout, solve
        if gt_hint["rows"] != gt_hint["cols"]:
            raise ValueError("current reader only supports square grids")
        p = parse_layout(path, gt_hint["rows"])
        return p, solve(p, cp_time=10)
    from jigsaw.robust_reader import read_and_solve            # never-crash entry point
    return read_and_solve(path, gt_hint["rows"], gt_hint["cols"], cp_time=10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--photos", type=int, default=5, help="number of Kodak photos (plus 7 extra domains)")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--reader", choices=["current", "robust"], default="current")
    args = ap.parse_args()
    photos = photo_set(args.photos)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    names = args.only or list(VARIATIONS)
    table = {}
    print(f"reader={args.reader}  photos={len(photos)}  sizes={args.sizes}")
    print(f"{'variation':16s} {'crash':>6s} {'shape':>6s} {'exact':>6s} {'piece':>6s} {'s/puz':>6s}")
    for vname in names:
        knobs = dict(VARIATIONS[vname])
        rows = []
        t0 = time.time()
        for n in args.sizes:
            for k, (pname, im) in enumerate(photos.items()):
                rect = knobs.pop("rect", None) if "rect" in knobs else None
                cfg_kw = dict(knobs)
                R, C = (rect if rect else (n, n))
                if rect and n != args.sizes[0]:
                    continue                    # rectangles: one size only
                cfg = RenderConfig(rows=R, cols=C, **{k2: v for k2, v in cfg_kw.items()})
                lay, gt = render(im, cfg, seed=1000 * n + k)
                path = SCRATCH / f"{vname}_{n}_{pname}.png"
                lay.save(path)
                rec = {"variation": vname, "n": n, "photo": pname, "crash": 0.0}
                try:
                    parsed, grid = run_reader(args.reader, path, {"rows": R, "cols": C})
                    rec.update(score(grid, gt)); rec["shape"] = shape_acc(parsed, gt)
                except Exception as e:
                    rec.update({"crash": 1.0, "exact": 0.0, "per_piece": 0.0, "shape": 0.0,
                                "error": f"{type(e).__name__}: {e}"[:200]})
                rows.append(rec)
                if rect:
                    knobs["rect"] = rect
        dt = (time.time() - t0) / max(len(rows), 1)
        mean = {m: float(np.mean([r[m] for r in rows])) for m in ("crash", "shape", "exact", "per_piece")}
        table[vname] = {**mean, "n_puzzles": len(rows), "rows": rows}
        print(f"{vname:16s} {mean['crash']:6.2f} {mean['shape']:6.3f} {mean['exact']:6.2f} "
              f"{mean['per_piece']:6.3f} {dt:6.2f}", flush=True)
    Path("results/stress").mkdir(parents=True, exist_ok=True)
    out = Path(f"results/stress/{args.reader}.json")
    out.write_text(json.dumps(table, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()

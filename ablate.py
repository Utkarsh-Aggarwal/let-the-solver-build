"""Component ablation on the DEV split only (paper Table: what each part contributes).

Configs (frozen solver code, switches only):
  shape_only : any assembly that obeys the tab/blank rules (all finite costs set to 0)
  colour_only: MGC colour cost, shape rules ignored (every edge may be anything)
  beam       : shape rules + colour, beam search only (no CP-SAT, no repair)
  full       : the frozen solver (beam + CP-SAT on low confidence + repair)
Usage: python ablate.py [--limit N] [--grids 4 8 12 16]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from jigsaw.jigshape import (allowed_positions, beam_solve, evaluate_jigshape, grid_rc,
                             load_gt, pair_costs_shaped, parse_layout, solve)


def run(cfg: str, d: Path, g: int):
    p = parse_layout(d / "layout.png", g)
    edges = p.edges.copy()
    if cfg == "shape_only":
        D = pair_costs_shaped(p)
        D = np.where(np.isfinite(D), 0.0, np.inf)
        R, C = grid_rc(p)
        grid = beam_solve(D, allowed_positions(p), R, 500, cols=C)
    elif cfg == "colour_only":
        p.masks = np.full((len(p.bodies), 4), 7, np.int8)
        grid = solve(p, 500)
    elif cfg == "beam":
        grid = solve(p, 500, repair=False, cp_threshold=0)
    else:
        grid = solve(p, 500)
    return evaluate_jigshape(grid, load_gt(d), edges)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--grids", type=int, nargs="+", default=[4, 8, 12, 16])
    ap.add_argument("--configs", nargs="+", default=["shape_only", "colour_only", "beam", "full"])
    a = ap.parse_args()
    ids = set(json.loads(Path("data/splits.json").read_text())["dev"])
    root = Path("data/jigshape/train")
    out = Path("results/ablation"); out.mkdir(parents=True, exist_ok=True)
    res = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    for g in a.grids:
        dirs = sorted(p for p in (root / f"grid_{g}x{g}").iterdir()
                      if p.name in ids and (p / "layout.png").exists())[:a.limit]
        for cfg in a.configs:
            rows, t0 = [], time.perf_counter()
            for d in dirs:
                try:
                    rows.append(run(cfg, d, g))
                except Exception:
                    rows.append({"exact": 0.0, "per_piece": 0.0, "adjacency": 0.0,
                                 "shape_compat": 0.0, "shape_read_acc": 0.0})
            m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            m.update(n=len(rows), sec=(time.perf_counter() - t0) / len(rows))
            res.setdefault(f"{g}x{g}", {})[cfg] = m
            print(g, cfg, {k: round(v, 3) for k, v in m.items()}, flush=True)
            (out / "summary.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

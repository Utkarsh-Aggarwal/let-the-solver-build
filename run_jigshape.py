"""Solve JigShape puzzles and score them.

Usage:
    .venv/bin/python run_jigshape.py --split dev           # tuning set (100 train images)
    .venv/bin/python run_jigshape.py --split test          # held-out: only at milestones!
Splits are defined in data/splits.json.
Writes predictions (competition JSON format) to results/jigshape/pred/<grid>/<id>.json
and a summary to results/jigshape/summary.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from jigsaw.jigshape import evaluate_jigshape, load_gt, parse_layout, solve, to_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "dev2", "test", "test2"], default="dev")
    ap.add_argument("--grids", type=int, nargs="+", default=[4, 8, 12, 16])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--width", type=int, default=500, help="beam width")
    ap.add_argument("--model", default=None, help="learned edge score, e.g. models/seamnet.pt")
    ap.add_argument("--tag", default="", help="suffix for the results folder")
    ap.add_argument("--reader", choices=["jigshape", "robust"], default="jigshape",
                    help="jigshape = original format-specific reader; robust = jigsaw/robust_reader.py")
    ap.add_argument("--rowmask", choices=["pair", "global", "auto"], default="auto",
                    help="colour-cost seam rows: pair = clean on both touching edges (fixed); "
                         "global = old bug-prone mask (clean on every piece)")
    ap.add_argument("--search", default="v1",
                    help="v1 = frozen search; v2 = v1 + jigsaw/search2.py (cheapest answer wins, "
                         "robust-reader fallback on errors); or comma list: exact_cp,corners,loops20")
    args = ap.parse_args()
    import jigsaw.jigshape as _J
    _J.ROWMASK = args.rowmask
    if args.search not in ("v1", "v2"):
        fx = set(args.search.split(","))
        _J.SEARCH.update(exact_cp="exact_cp" in fx, corners="corners" in fx,
                         max_loops=20 if "loops20" in fx else 5)

    split = json.loads(Path("data/splits.json").read_text())
    if args.split == "test2":            # pool2's locked 20%: milestones only
        from jigsaw.holdout import holdout_ids
        ids = set(holdout_ids("jigshape_pool2", milestone=True))
    else:
        ids = set(split[args.split])
    root = Path("data/jigshape") / ("validation" if args.split == "test" else "train")
    out = Path("results/jigshape") / (args.split + (f"_{args.tag}" if args.tag else ""))
    cost_fn = None
    if args.model:
        from jigsaw.edge_model import learned_costs, load_model
        net = load_model(args.model)
        cost_fn = lambda p, D: learned_costs(p, net, D)
    summary = {}
    for g in args.grids:
        dirs = sorted(p for p in (root / f"grid_{g}x{g}").iterdir()
                      if p.name in ids and (p / "layout.png").exists())[:args.limit]
        (out / "pred" / f"{g}x{g}").mkdir(parents=True, exist_ok=True)
        rows, fails, t0, nfall = [], [], time.perf_counter(), 0
        for d in dirs:
            try:
                if args.reader == "robust":
                    from jigsaw.robust_reader import read_and_solve
                    p, grid = read_and_solve(d / "layout.png", g, g, width=args.width, cost_fn=cost_fn)
                    if p is None:
                        raise RuntimeError("robust reader failed; identity fallback")
                elif args.search == "v2":
                    from jigsaw.search2 import solve_layout
                    p, grid, rung = solve_layout(d / "layout.png", g, args.width)
                    nfall += rung != "L1"
                else:
                    p = parse_layout(d / "layout.png", g)
                    grid = solve(p, args.width, cost_fn=cost_fn)
            except Exception as e:   # record and keep going
                fails.append((d.name, f"error: {e}"))
                rows.append({"exact": 0.0, "per_piece": 0.0, "adjacency": 0.0,
                             "shape_compat": 0.0, "shape_read_acc": 0.0})
                continue
            (out / "pred" / f"{g}x{g}" / f"{d.name}.json").write_text(json.dumps(to_json(grid)))
            m = evaluate_jigshape(grid, load_gt(d), None if p is None else p.edges)
            m.setdefault("shape_read_acc", 0.0)
            rows.append(m)
            if m["exact"] < 1:
                fails.append((d.name, " ".join(f"{k}={v:.2f}" for k, v in m.items())))
        dt = (time.perf_counter() - t0) / max(len(dirs), 1)
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        # Anti-snooping: on the test split keep scores only, never which puzzles failed,
        # so no fix can be aimed at a specific test puzzle. Predictions are still written.
        hide = args.split in ("test", "test2")
        summary[f"{g}x{g}"] = {**mean, "n": len(rows), "sec_per_puzzle": dt,
                               "n_failures": len(fails), "n_fallback": nfall, "failures": [] if hide else fails}
        print(f"{g}x{g} ({len(rows)} puzzles): " + " ".join(f"{k}={v:.4f}" for k, v in mean.items())
              + f"  {dt:.2f}s/puzzle  failures={len(fails)} fallbacks={nfall}", flush=True)
        for name, info in ([] if hide else fails[:10]):
            print(f"    FAIL {name}: {info}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    from jigsaw.ledger import log_run
    log_run(args.split, {k: v for k, v in vars(args).items() if k != "split"}, summary)


if __name__ == "__main__":
    main()

"""Why did each failed puzzle fail? Search or scoring? (Day-1 item 1.6 of the plan)

For every failed puzzle in a run, compare the total seam cost of the TRUE arrangement with
the cost of OUR answer, under the same cost the solver used:
  SEARCH     truth is cheaper   -> the score was right, the search missed it
  SCORE      ours is cheaper    -> the score prefers a wrong answer (needs a better score)
  TIE        equal cost         -> the score cannot tell them apart
  IDENTICAL  every misplaced piece is pixel-identical to the piece that belongs there
             (truly ambiguous; no method can do better)

Usage:
    .venv/bin/python diagnose.py --run results/jigshape/dev_rowfix --split dev
Refuses test splits: failure analysis on test is snooping.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import jigsaw.jigshape as J
from jigsaw.refine import grid_cost


def _grid(mapping: dict, n: int) -> np.ndarray:
    g = np.empty((n, n), int)
    for k, (r, c) in mapping.items():
        g[r, c] = int(k)
    return g


def verdict(p, true: np.ndarray, ours: np.ndarray, D: np.ndarray) -> tuple[str, float, float]:
    A = J.allowed_positions(p)
    Ds = np.where(np.isfinite(D), D, 1e12)
    ct, co = grid_cost(Ds, true, A), grid_cost(Ds, ours, A)
    wrong = true != ours
    if wrong.any() and all(np.array_equal(p.full[a], p.full[b]) and np.array_equal(p.full_fg[a], p.full_fg[b])
                           for a, b in zip(true[wrong], ours[wrong])):
        return "IDENTICAL", ct, co
    if abs(ct - co) <= 1e-9 * max(abs(ct), 1.0):
        return "TIE", ct, co
    return ("SEARCH" if ct < co else "SCORE"), ct, co


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results folder with summary.json and pred/")
    ap.add_argument("--split", choices=["dev", "dev2"], required=True)
    ap.add_argument("--rowmask", choices=["pair", "global", "auto"], default="auto")
    ap.add_argument("--model", default=None, help="also judge under the learned cost")
    args = ap.parse_args()
    J.ROWMASK = args.rowmask
    run = Path(args.run)
    summary = json.loads((run / "summary.json").read_text())
    net = None
    if args.model:
        from jigsaw.edge_model import learned_costs, load_model
        net = load_model(args.model)
    rows, counts = [], Counter()
    for gname, s in summary.items():
        n = int(gname.split("x")[0])
        for name, _ in s.get("failures", []):
            d = Path("data/jigshape/train") / f"grid_{gname}" / name
            pred = run / "pred" / gname / f"{name}.json"
            if not pred.exists():
                rows.append({"grid": gname, "name": name, "verdict": "CRASH"}); counts[(gname, "CRASH")] += 1
                continue
            p = J.parse_layout(d / "layout.png", n)
            true, ours = _grid(J.load_gt(d)["id_to_position"], n), _grid(json.loads(pred.read_text()), n)
            D = J.pair_costs_shaped(p)
            v, ct, co = verdict(p, true, ours, D)
            rec = {"grid": gname, "name": name, "verdict": v, "per_piece": float((true == ours).mean()),
                   "cost_truth": ct, "cost_ours": co}
            if net is not None:
                Dl = learned_costs(p, net, D)
                rec["verdict_learned"] = verdict(p, true, ours, Dl)[0]
            rows.append(rec); counts[(gname, v)] += 1
            print(f"{gname:6s} {name:28s} {v:9s} pieces={rec['per_piece']:.2f} "
                  f"truth={ct:.4g} ours={co:.4g}" + (f" learned={rec['verdict_learned']}" if net else ""), flush=True)
    (run / "diagnosis.json").write_text(json.dumps(rows, indent=1))
    print("\nTotals:", dict(counts))


if __name__ == "__main__":
    main()

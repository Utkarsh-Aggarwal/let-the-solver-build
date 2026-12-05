"""E04a: is it really search? Exact CP-SAT on the SAME objective the answers are judged by.

The default solver's CP pass maximises a bonus on each piece's top-2 favourite neighbours,
not the total seam cost. Here we MINIMISE the total MGC seam cost exactly:
    min  sum_{(i,j) placed side by side} D[d,i,j]
with each piece's top-K candidate neighbours per direction (K = 10, widened to 30 / 80 only
if the model has no solution; never chosen using the truth), hard shape rules, warm-started from our answer, with a time limit.

Per failure it reports:
  truth_rank_max   worst rank of a true neighbour in its piece's candidate list
                   (> K means PAIR-LIST-CUT: the truth is impossible for this model)
  cost_truth, cost_ours, cost_cp, bound   in the same integer units
Verdicts (plan section 4, Day 2):
  SCORE               truth is not cheaper than ours (not a search failure)
  SEARCH-confirmed    cost_cp <= cost_truth, or CP returns the truth
  OBJECTIVE-MISMATCH  cost_ours already within 1% of the proven lower bound
  PAIR-LIST-CUT       a true pair is outside the top-K lists
  UNRESOLVED          none of the above within the time limit

Usage: python e04a_exact.py --items failures.json --k 10 --time 180
failures.json: [{"grid": "16x16", "name": ..., "pred": path, "layout": path, "gt": path}, ...]
DEV / DEV2 ONLY.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import jigsaw.jigshape as J


def _grid(mapping: dict, n: int) -> np.ndarray:
    g = np.empty((n, n), int)
    for k, (r, c) in mapping.items():
        g[r, c] = int(k)
    return g


def int_costs(D: np.ndarray) -> np.ndarray:
    """Finite costs -> non-negative ints (1000 = median finite cost); inf stays -1."""
    f = np.isfinite(D)
    med = np.median(D[f])
    Q = np.full(D.shape, -1, np.int64)
    Q[f] = np.clip(np.round(D[f] / med * 1000), 0, 10**7).astype(np.int64)
    return Q


def int_grid_cost(Q: np.ndarray, g: np.ndarray) -> int | None:
    a = Q[0, g[:, :-1], g[:, 1:]]
    b = Q[1, g[:-1, :], g[1:, :]]
    if (a < 0).any() or (b < 0).any():
        return None                                # breaks a shape rule
    return int(a.sum() + b.sum())


def candidate_lists(Q: np.ndarray, K: int):
    """For each direction and piece i: its K cheapest compatible partners j."""
    out = []
    for d in range(2):
        lists = []
        for i in range(Q.shape[1]):
            js = np.where(Q[d, i] >= 0)[0]
            lists.append(js[np.argsort(Q[d, i, js], kind="stable")][:K])
        out.append(lists)
    return out


def exact_min(p, Q: np.ndarray, allowed: np.ndarray, K: int, hint: np.ndarray,
              time_limit: float, workers: int = 8):
    from ortools.sat.python import cp_model
    R, C = J.grid_rc(p)
    N = R * C
    M = p.masks if p.masks is not None else (1 << p.edges).astype(np.int8)
    m = cp_model.CpModel()
    x = {(c, i): m.NewBoolVar("") for c in range(N) for i in range(N) if allowed[c, i]}
    for c in range(N):
        m.AddExactlyOne([x[c, i] for i in range(N) if (c, i) in x])
    for i in range(N):
        m.AddExactlyOne([x[c, i] for c in range(N) if (c, i) in x])
    row = [m.NewIntVar(0, R - 1, "") for _ in range(N)]
    col = [m.NewIntVar(0, C - 1, "") for _ in range(N)]
    for i in range(N):
        m.Add(row[i] == sum((c // C) * x[c, i] for c in range(N) if (c, i) in x))
        m.Add(col[i] == sum((c % C) * x[c, i] for c in range(N) if (c, i) in x))
    cand = candidate_lists(Q, K)
    terms = []
    # side 1 = right, side 2 = bottom. A piece whose side is surely not flat must have
    # exactly one neighbour there, chosen from its candidate list.
    for d, (side, dr, dc) in enumerate(((1, 0, 1), (2, 1, 0))):
        for i in range(N):
            zs = []
            for j in cand[d][i]:
                j = int(j)
                z = m.NewBoolVar("")
                m.Add(row[j] == row[i] + dr).OnlyEnforceIf(z)
                m.Add(col[j] == col[i] + dc).OnlyEnforceIf(z)
                zs.append(z)
                terms.append(int(Q[d, i, j]) * z)
            if M[i, side] & 1 == 0:          # cannot be flat -> must have a neighbour
                m.AddExactlyOne(zs) if zs else m.AddBoolOr([])   # no candidates: infeasible
            else:                             # may be on the border: at most one
                if zs:
                    m.AddAtMostOne(zs)
            # if it IS placed with a neighbour on this side, that neighbour must be a candidate:
            # enforced through the flat logic: a non-flat side always has a neighbour.
    m.Minimize(sum(terms))
    for c in range(N):
        h = int(hint.ravel()[c])
        if (c, h) in x:
            m.AddHint(x[c, h], 1)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, None, s.StatusName(st)
    g = np.zeros(N, int)
    for (c, i), v in x.items():
        if s.Value(v):
            g[c] = i
    return g.reshape(R, C), int(s.BestObjectiveBound()), s.StatusName(st)


def truth_rank_max(Q: np.ndarray, true: np.ndarray) -> int:
    worst = 0
    for d, (a, b) in enumerate(((true[:, :-1], true[:, 1:]), (true[:-1, :], true[1:, :]))):
        for i, j in zip(a.ravel(), b.ravel()):
            js = np.where(Q[d, i] >= 0)[0]
            order = js[np.argsort(Q[d, i, js], kind="stable")]
            pos = np.where(order == j)[0]
            worst = max(worst, int(pos[0]) + 1 if len(pos) else 10**6)
    return worst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--time", type=float, default=180)
    ap.add_argument("--out", default="e04a_results.json")
    args = ap.parse_args()
    res = []
    for it in json.load(open(args.items)):
        n = int(it["grid"].split("x")[0])
        p = J.parse_layout(it["layout"], n)
        true = _grid(json.load(open(it["gt"]))["id_to_position"], n)
        ours = _grid(json.load(open(it["pred"])), n)
        D = J.pair_costs_shaped(p)
        Q = int_costs(D)
        A = J.allowed_positions(p)
        t0 = time.time()
        for K in (args.k, 30, 80):        # widen only when the model has NO solution (truth not used)
            g, bound, status = exact_min(p, Q, A, K, ours, args.time)
            if status != "INFEASIBLE":
                break
        rec = {**{k: it[k] for k in ("grid", "name")}, "K": K, "status": status, "sec": round(time.time() - t0, 1),
               "truth_rank_max": truth_rank_max(Q, true),
               "cost_truth": int_grid_cost(Q, true), "cost_ours": int_grid_cost(Q, ours),
               "cost_cp": None if g is None else int_grid_cost(Q, g), "bound": bound,
               "pp_ours": float((ours == true).mean()),
               "pp_cp": None if g is None else float((g == true).mean())}
        ct, co, cc, lb = rec["cost_truth"], rec["cost_ours"], rec["cost_cp"], bound
        if ct is not None and co is not None and ct >= co:
            v = "SCORE"                    # truth is not cheaper: the score is wrong, not the search
        elif rec["truth_rank_max"] > K:
            v = "PAIR-LIST-CUT"
        elif g is not None and (rec["pp_cp"] == 1.0 or (cc is not None and ct is not None and cc <= ct)):
            v = "SEARCH-confirmed"
        elif co is not None and lb is not None and co <= 1.01 * lb:
            v = "OBJECTIVE-MISMATCH"
        else:
            v = "UNRESOLVED"
        rec["verdict"] = v
        res.append(rec)
        print(json.dumps(rec), flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

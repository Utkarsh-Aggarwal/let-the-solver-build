"""Dev-only experiment: v2 search (jigsaw/search2.py) on top of the frozen v1 answers.
Run the base solver first: python run_jigshape.py --split dev --tag auto
Usage: python try2.py --grids 12 16 [--only-fail] [--procs 4]"""
import argparse, json, time, warnings
from pathlib import Path
from multiprocessing import Pool
import numpy as np
warnings.filterwarnings("ignore")
import jigsaw.jigshape as J
from jigsaw.search2 import solve2

V1 = Path("results/jigshape/dev_auto")   # written by: python run_jigshape.py --split dev --tag auto

def grid_of(m, n):
    g = np.empty((n, n), int)
    for k, (r, c) in m.items():
        g[r, c] = int(k)
    return g

def one(args):
    n, name, polish = args
    d = Path("data/jigshape/train") / f"grid_{n}x{n}" / name
    p = J.parse_layout(d / "layout.png", n)
    g1 = grid_of(json.loads((V1 / "pred" / f"{n}x{n}" / f"{name}.json").read_text()), n)
    gt = J.load_gt(d)
    t0 = time.time(); info = {}
    g = solve2(p, g1=g1, polish=polish, info=info)
    m1, m2 = J.evaluate_jigshape(g1, gt), J.evaluate_jigshape(g, gt)
    return dict(n=n, name=name, v1=m1["exact"], v2=m2["exact"], pp1=m1["per_piece"], pp2=m2["per_piece"],
                chosen=info["chosen"], sec=round(time.time() - t0, 1), pred=J.to_json(g),
                costs={k: float(v) for k, v in info["costs"].items()})

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", type=int, nargs="+", default=[4, 8, 12, 16])
    ap.add_argument("--only-fail", action="store_true")
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="results/search2_dev.json")
    a = ap.parse_args()
    summ = json.loads((V1 / "summary.json").read_text())
    ids = set(json.loads(Path("data/splits.json").read_text())["dev"])
    jobs = []
    for n in a.grids:
        names = ([f[0] for f in summ[f"{n}x{n}"]["failures"]] if a.only_fail else
                 sorted(x.name for x in (Path("data/jigshape/train") / f"grid_{n}x{n}").iterdir() if x.name in ids))
        jobs += [(n, x, not a.no_polish) for x in names]
    res = []
    with Pool(a.procs) as pool:
        for r in pool.imap_unordered(one, jobs):
            res.append(r)
            if r["v1"] != r["v2"] or r["v2"] < 1:
                print(f"{r['n']:2d} {r['name']:26s} v1={r['pp1']:.2f} v2={r['pp2']:.2f} {r['chosen']:8s} {r['sec']}s", flush=True)
    for n in a.grids:
        rr = [r for r in res if r["n"] == n]
        print(f"{n}x{n} n={len(rr)} EM v1={np.mean([r['v1'] for r in rr]):.3f} v2={np.mean([r['v2'] for r in rr]):.3f} "
              f"PA v1={np.mean([r['pp1'] for r in rr]):.4f} v2={np.mean([r['pp2'] for r in rr]):.4f} "
              f"fixed={sum(r['v2']>r['v1'] for r in rr)} broke={sum(r['v2']<r['v1'] for r in rr)} "
              f"sec med={np.median([r['sec'] for r in rr]):.1f} max={max(r['sec'] for r in rr):.1f}")
    if not a.only_fail:
        json.dump(res, open(a.out, "w"))

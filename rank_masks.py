"""Score quality independent of search luck: for each row mask, the share of true
neighbour pairs ranked #1 among shape-compatible candidates (both directions).
Usage: python rank_masks.py --split dev2 [--grids 8 16]   (dev / dev2 only)"""
import argparse, json
from pathlib import Path
import numpy as np
import jigsaw.jigshape as J

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["dev", "dev2"], required=True)
ap.add_argument("--grids", type=int, nargs="+", default=[4, 8, 12, 16])
a = ap.parse_args()
ids = set(json.load(open("data/splits.json"))[a.split])
out = {}
for g in a.grids:
    hit = {m: [0, 0] for m in ("global", "pair", "auto")}
    for d in sorted(Path(f"data/jigshape/train/grid_{g}x{g}").iterdir()):
        if d.name not in ids:
            continue
        p = J.parse_layout(d / "layout.png", g)
        pos = {int(k): tuple(v) for k, v in J.load_gt(d)["id_to_position"].items()}
        at = {v: k for k, v in pos.items()}
        for m in hit:
            D = J.pair_costs_shaped(p, rowmask=m)
            for i, (r, c) in pos.items():
                for dd, nb in ((0, (r, c + 1)), (1, (r + 1, c))):
                    if nb in at:
                        hit[m][1] += 1
                        hit[m][0] += int(np.argmin(D[dd, i]) == at[nb])
    out[f"{g}x{g}"] = {m: round(h / max(n, 1), 4) for m, (h, n) in hit.items()}
    print(g, out[f"{g}x{g}"], flush=True)
Path("results/rank_masks").mkdir(parents=True, exist_ok=True)
json.dump(out, open(f"results/rank_masks/{a.split}.json", "w"), indent=1)

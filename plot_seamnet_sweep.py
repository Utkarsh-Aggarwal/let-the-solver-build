"""Plot results/seamnet_sweep/results.json -> curves.png and print a markdown table."""
import json, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = "results/seamnet_sweep"
R = json.load(open(f"{d}/results.json"))
runs = R["runs"]
grp = defaultdict(list)
for r in runs:
    grp[(r["frac"], r["width"])].append(r)
def agg(key, k):
    v = [r[k] for r in grp[key]]; return np.mean(v), (np.std(v) if len(v) > 1 else 0.0), len(v)
rows = []
for key in sorted(grp):
    r0 = grp[key][0]
    rows.append((key, r0, {k: agg(key, k) for k in ("train_loss", "val_loss", "rank1_dev_mean", "train_time_s")}))
print("| frac | width | params | train photos | n seeds | train loss | val loss | dev rank-1 (8x8 / 16x16 / mean) | time s |\n|---|---|---|---|---|---|---|---|---|")
for key, r0, a in rows:
    g8 = np.mean([r["rank1_dev"]["8"] for r in grp[key]]); g16 = np.mean([r["rank1_dev"]["16"] for r in grp[key]])
    print(f"| {key[0]} | {key[1]} | {r0['params']} | {r0['train_photos']} | {a['train_loss'][2]} | {a['train_loss'][0]:.4f} | "
          f"{a['val_loss'][0]:.4f}+-{a['val_loss'][1]:.4f} | {g8:.4f} / {g16:.4f} / {a['rank1_dev_mean'][0]:.4f}+-{a['rank1_dev_mean'][1]:.4f} | {a['train_time_s'][0]:.0f} |")
fig, ax = plt.subplots(2, 2, figsize=(10, 7))
lc = [(k, r0, a) for k, r0, a in rows if k[1] == 32]
cap = [(k, r0, a) for k, r0, a in rows if k[0] == 1.0]
cap.sort(key=lambda t: t[1]["params"])
mgc = np.mean(list(R["mgc_baseline_rank1_dev"].values()))
for j, (rs, xs, title, logx) in enumerate([(lc, lambda k, r0: r0["train_photos"], "Learning curve (width 32)", True),
                                           (cap, lambda k, r0: r0["params"], "Capacity (100% data)", True)]):
    x = [xs(k, r0) for k, r0, a in rs]
    for i, (m, lab) in enumerate([("rank1_dev_mean", "dev rank-1 (mean of 8x8,16x16)"), ("val_loss", "validation loss")]):
        y = [a[m][0] for k, r0, a in rs]; e = [a[m][1] for k, r0, a in rs]
        ax[i][j].errorbar(x, y, yerr=e, marker="o", capsize=3, label=m)
        for k, r0, a in rs:   # individual seeds
            ax[i][j].scatter([xs(k, r0)] * len(grp[k]), [r[m] for r in grp[k]], c="gray", s=10, alpha=.6)
        ax[i][j].set_xscale("log"); ax[i][j].set_ylabel(lab); ax[i][j].set_xlabel("training photos" if j == 0 else "parameters")
        ax[i][j].set_title(title); ax[i][j].grid(alpha=.3)
        if m == "rank1_dev_mean": ax[i][j].axhline(mgc, ls="--", c="r", label="MGC colour baseline")
ax[0][0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{d}/curves.png", dpi=130)

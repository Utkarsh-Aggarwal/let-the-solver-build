"""Model-complexity evidence for SeamNet: learning curve (fraction of training photos) and
capacity sweep (channel width). Trains ONLY on splits.json model_train + cnn_extra photos;
early stopping uses an 80/20 by-photo split of those photos; the ranking metric is measured
on the 'dev' split only (fraction of true right/below neighbours ranked #1 among
shape-compatible candidates, as in eval_ranking.py).

Usage: JIGSAW_DATA=DIR python seamnet_sweep.py --out DIR [--limit N] [--epochs 8] [--seeds 0 1]
"""
from __future__ import annotations

import argparse, json, math, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

import fetch_data
from build_seam_dataset import puzzle_patches
from jigsaw.edge_model import SeamNet, device, learned_costs
from jigsaw.jigshape import load_gt, pair_costs_shaped, parse_layout

FORBIDDEN = ["dev", "dev2", "vlm_A", "vlm_B", "test", "test2"]


def get_files(root: str, g: int, name: str):
    return [f"{root}/grid_{g}x{g}/{name}/{fn}" for fn in ("ground_truth.json", "layout.png")]


def ensure(rels: list[str]) -> None:
    with ThreadPoolExecutor(8) as ex:
        bad = [r for r in ex.map(fetch_data.fetch, rels) if r]
    assert not bad, f"download failed: {bad[:5]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/seamnet_sweep")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--widths", type=int, nargs="+", default=[8, 16, 64])   # + width 32 (=1x) in the curve
    ap.add_argument("--grids", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--extra_grid", type=int, default=8)                    # cnn_extra photos use this grid
    ap.add_argument("--limit", type=int, default=None, help="photos per source/dev grid (testing only)")
    ap.add_argument("--rank_limit", type=int, default=None, help="dev photos used for the rank-1 metric")
    ap.add_argument("--allow_cpu", action="store_true", help="run without a GPU (smoke tests only)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sp = json.loads(fetch_data.SPLITS_FILE.read_text())
    fetch_data.check_disjoint(sp)

    # ---- training photos: model_train (per grid) + cnn_extra
    photos = []                                   # (name, grid)
    for g in a.grids:
        photos += [(n, g) for n in sorted(sp["model_train"][str(g)])[:a.limit]]
    photos += [(n, a.extra_grid) for n in sorted(sp["cnn_extra"])[:a.limit]]
    names = {n for n, _ in photos}
    assert len(names) == len(photos), "a photo appears twice"
    S = fetch_data._sets(sp)
    for k in FORBIDDEN:
        assert k in S, k
        assert not (names & S[k]), f"LEAK: training photos overlap {k}"
    if not a.allow_cpu and not torch.cuda.is_available():
        raise SystemExit("NO GPU: refusing to run the sweep on CPU (pass --allow_cpu for smoke tests)")
    dev_names = sorted(sp["dev"])[:a.rank_limit or a.limit]
    assert not (names & set(dev_names))
    print(f"train photos {len(photos)} (disjoint from {FORBIDDEN}); dev photos {len(dev_names)} x grids {a.grids}", flush=True)

    # ---- download
    rels = [r for n, g in photos for r in get_files("train", g, n)]
    rels += [r for n in dev_names for g in a.grids for r in get_files("train", g, n)]
    t0 = time.time(); ensure(rels); print(f"downloaded/verified {len(rels)} files in {time.time() - t0:.0f}s", flush=True)

    # ---- by-photo 80/20 split (seeded) + nested subsets of the 80%
    order = np.random.default_rng(0).permutation(len(photos))
    n_val = max(1, round(0.2 * len(photos)))
    val_idx, pool_idx = order[:n_val], order[n_val:]          # pool_idx order defines nested subsets
    print(f"val photos {len(val_idx)}, train pool {len(pool_idx)}", flush=True)

    # ---- build patches per photo (rng depends only on photo index -> identical across subsets)
    t0 = time.time()
    per_photo = []
    for k, (n, g) in enumerate(photos):
        d = Path(fetch_data.DATA_DIR) / "train" / f"grid_{g}x{g}" / n
        parts = puzzle_patches(d, g, np.random.default_rng([0, k]))
        per_photo.append((np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts])))
        if k % 50 == 0:
            print(f"  patches {k}/{len(photos)} {time.time() - t0:.0f}s", flush=True)

    def gather(idx):
        return (np.concatenate([per_photo[i][0] for i in idx]), np.concatenate([per_photo[i][1] for i in idx]).astype(np.float32))
    Xv, yv = gather(val_idx)

    # ---- dev ranking set (parsed once)
    dev = []
    for g in a.grids:
        for n in dev_names:
            d = Path(fetch_data.DATA_DIR) / "train" / f"grid_{g}x{g}" / n
            p = parse_layout(d / "layout.png", g); gt = load_gt(d)
            at = {tuple(v): int(kk) for kk, v in gt["id_to_position"].items()}
            D = pair_costs_shaped(p)
            true = [(dd, i, at[(r + dr, c + dc)]) for dd, (dr, dc) in enumerate(((0, 1), (1, 0)))
                    for (r, c), i in at.items() if (r + dr, c + dc) in at]
            dev.append((g, p, D, true))
    base = {}
    for g in a.grids:
        t = h = 0
        for gg, p, D, true in dev:
            if gg == g:
                t += len(true); h += sum(np.argmin(D[dd, i]) == j for dd, i, j in true)
        base[g] = h / t
    print("MGC baseline ranked #1 on dev:", base, flush=True)

    dev_t = device()

    def rank_metric(model):
        model.eval(); res = {}; t_rank = time.time()
        for g in a.grids:
            t = h = 0
            for gg, p, D, true in dev:
                if gg != g:
                    continue
                L = learned_costs(p, model, D)
                t += len(true); h += sum(np.argmin(L[dd, i]) == j for dd, i, j in true)
            res[g] = h / t
        print(f"    rank metric {time.time() - t_rank:.0f}s", flush=True)
        return res

    lossf = nn.BCEWithLogitsLoss()

    def to_t(Xg):
        return Xg.permute(0, 3, 1, 2).float().div_(255.0)

    def run(frac: float, width: int, seed: int) -> dict:
        npool = max(1, math.ceil(frac * len(pool_idx)))
        sub = pool_idx[:npool]
        X, y = gather(sub)
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = SeamNet(width).to(dev_t)
        params = sum(q.numel() for q in model.parameters())
        Xg = torch.from_numpy(X).to(dev_t); yg = torch.from_numpy(y).to(dev_t)
        Xvg = torch.from_numpy(Xv).to(dev_t); yvg = torch.from_numpy(yv).to(dev_t)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        spe = max(1, len(X) // a.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * spe)
        best = (1e9, None, None); hist = []; t0 = time.time()
        for ep in range(a.epochs):
            model.train(); perm = torch.from_numpy(rng.permutation(len(X))).to(dev_t); tl = 0.0
            for k in range(spe):
                b = perm[k * a.batch:(k + 1) * a.batch]
                xb = to_t(Xg[b])
                if rng.random() < 0.5:
                    xb = xb.flip(2)
                loss = lossf(model(xb), yg[b])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
            model.eval(); vl = 0.0; acc = 0
            with torch.no_grad():
                for k in range(0, len(Xv), 4096):
                    lg = model(to_t(Xvg[k:k + 4096])); yt = yvg[k:k + 4096]
                    vl += lossf(lg, yt).item() * len(yt); acc += ((lg > 0).float() == yt).sum().item()
            vl /= len(Xv)
            hist.append({"epoch": ep + 1, "train_loss": tl / spe, "val_loss": vl, "val_acc": acc / len(Xv)})
            if vl < best[0]:
                best = (vl, ep, {k: v.detach().clone() for k, v in model.state_dict().items()})
        train_time = time.time() - t0
        model.load_state_dict(best[2])                      # early stopping: best val-loss epoch
        rk = rank_metric(model)
        h = hist[best[1]]
        r = {"frac": frac, "width": width, "seed": seed, "params": params, "train_photos": int(len(sub)),
             "train_patches": int(len(X)), "val_patches": int(len(Xv)), "best_epoch": best[1] + 1,
             "train_loss": h["train_loss"], "val_loss": h["val_loss"], "val_acc": h["val_acc"],
             "final_train_loss": hist[-1]["train_loss"], "final_val_loss": hist[-1]["val_loss"],
             "rank1_dev": {str(g): v for g, v in rk.items()}, "rank1_dev_mean": float(np.mean(list(rk.values()))),
             "train_time_s": train_time, "history": hist}
        print(f"frac {frac} width {width} seed {seed}: params {params} train {h['train_loss']:.4f} val {h['val_loss']:.4f} "
              f"rank1 {rk} best_ep {best[1] + 1} {train_time:.0f}s", flush=True)
        return r

    configs = [(f, 32) for f in a.fracs] + [(1.0, w) for w in a.widths]
    results = {"args": vars(a), "mgc_baseline_rank1_dev": {str(g): v for g, v in base.items()},
               "n_train_photos_total": len(photos), "n_val_photos": int(len(val_idx)), "n_pool_photos": int(len(pool_idx)),
               "n_dev_photos": len(dev_names), "runs": []}
    for seed in a.seeds:
        for f, w in configs:
            results["runs"].append(run(f, w, seed))
            (out / "results.json").write_text(json.dumps(results, indent=1))
    print("done")


if __name__ == "__main__":
    main()

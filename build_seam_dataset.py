"""Build training data for the learned edge score from the MODEL-TRAIN puzzles only
(data/splits.json -> model_train; disjoint from dev and test).

For every true seam (label 1) we add the 2 hardest wrong partners (same-shape-compatible,
lowest MGC colour cost) and 1 random compatible wrong partner (label 0).
Patches are halved in size: (64, 24, 3) uint8.

Usage: .venv/bin/python build_seam_dataset.py
Output: data/seams_train.npz  with X, y, puzzle (index, for splitting by puzzle)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jigsaw.jigshape import load_gt, pair_costs_shaped, parse_layout
from jigsaw.seams import seam_patches

MAX_POS = 200


def half(x: np.ndarray) -> np.ndarray:
    """2x2 average pooling: (K, 128, 48, 3) -> (K, 64, 24, 3)."""
    K, H, W, C = x.shape
    return x.reshape(K, H // 2, 2, W // 2, 2, C).mean(axis=(2, 4)).astype(np.uint8)


def puzzle_patches(d: Path, g: int, rng) -> list:
    """Training patches of one puzzle folder: list of (X, y) per direction (same logic as before)."""
    out = []
    p = parse_layout(d / "layout.png", g)
    gt = load_gt(d)
    at = {tuple(v): int(k) for k, v in gt["id_to_position"].items()}
    D = pair_costs_shaped(p)
    for dd, (dr, dc) in enumerate(((0, 1), (1, 0))):
        pos = [(at[(r, c)], at[(r + dr, c + dc)]) for (r, c) in at if (r + dr, c + dc) in at]
        if len(pos) > MAX_POS // 2:
            pos = [pos[k] for k in rng.choice(len(pos), MAX_POS // 2, replace=False)]
        pairs, labels = [], []
        for i, jt in pos:
            pairs.append((i, jt)); labels.append(1)
            ok = np.flatnonzero(np.isfinite(D[dd, i]))
            ok = ok[ok != jt]
            if len(ok) == 0:
                continue
            hard = ok[np.argsort(D[dd, i, ok])[:2]]
            for j in hard:
                pairs.append((i, int(j))); labels.append(0)
            pairs.append((i, int(rng.choice(ok)))); labels.append(0)
        X = half(seam_patches(p, np.array(pairs), dd))
        out.append((X, np.array(labels, np.uint8)))
    return out


def main() -> None:
    sp = json.loads(Path("data/splits.json").read_text())["model_train"]
    rng = np.random.default_rng(0)
    Xs, ys, ps = [], [], []
    pid = 0
    for g, ids in sp.items():
        g = int(g)
        for name in ids:
            d = Path(f"data/jigshape/train/grid_{g}x{g}/{name}")
            if not (d / "layout.png").exists():
                continue
            for X, y in puzzle_patches(d, g, rng):
                Xs.append(X); ys.append(y); ps.append(np.full(len(y), pid))
            pid += 1
        print(f"grid {g}: done, {sum(len(y) for y in ys)} patches so far", flush=True)
    X, y, pz = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ps)
    np.savez_compressed("data/seams_train.npz", X=X, y=y, puzzle=pz)
    print(f"saved {len(y)} patches ({y.mean():.2%} positive) from {pid} puzzles, {X.nbytes / 1e9:.2f} GB in memory")


if __name__ == "__main__":
    main()

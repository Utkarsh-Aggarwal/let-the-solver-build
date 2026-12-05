"""Download JigShape puzzles from Hugging Face (works on the Mac and inside a Kaggle notebook).

Usage:
    python fetch_data.py --split dev            # 100 train images x 4 sizes   (tuning)
    python fetch_data.py --split test           # validation split             (milestones only)
    python fetch_data.py --split model_train    # 480 train images             (the ONLY split models may be trained on)
    python fetch_data.py --split dev2           # fresh tuning-confirmation set (pool2)
    python fetch_data.py --split test2          # pool2 locked 20%: milestones only
    python fetch_data.py --split dev --grids 4 8 --limit 20

Every image is checked after download (truncated PNGs are re-fetched), because a
truncated file once silently broke 6 puzzles.

Data-leak guard: `model_train` is disjoint from `dev` and `test` by construction
(see data/splits.json). check_disjoint() verifies it and runs on every call.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

REPO = "https://huggingface.co/datasets/ShawnLi02/JigShape-Train/resolve/main"
DATA_DIR = Path(os.environ.get("JIGSAW_DATA", "data/jigshape"))
SPLITS_FILE = Path(os.environ.get("JIGSAW_SPLITS", "data/splits.json"))


POOL2 = ["dev2", "vlm_A", "vlm_B", "cnn_extra"]   # work splits of the 1000-photo pool2


def _sets(sp: dict) -> dict[str, set]:
    """Every split as a set of photo ids, including the locked 20% holdout (test2)."""
    from jigsaw.holdout import _load
    out = {"dev": set(sp["dev"]), "test": set(sp["test"]),
           "model_train": {i for ids in sp["model_train"].values() for i in ids}}
    out.update({k: set(sp.get(k, [])) for k in POOL2})
    hd = _load().get("jigshape_pool2")
    if hd:
        out["test2"] = set(hd["holdout"])
    return out


def check_disjoint(sp: dict) -> None:
    """Every pair of splits must share no photo (at any grid size)."""
    S = _sets(sp)
    names = sorted(S)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            bad = S[names[a]] & S[names[b]]
            if bad:
                raise SystemExit(f"DATA LEAK: {names[a]} & {names[b]} share {sorted(bad)[:5]} ... refusing")


def jobs(sp: dict, split: str, grids: list[int], limit: int | None):
    for g in grids:
        if split == "model_train":
            ids, root = sp["model_train"][str(g)], "train"
        elif split == "test":
            ids, root = sp["test"], "validation"
        elif split == "test2":
            from jigsaw.holdout import holdout_ids
            ids, root = holdout_ids("jigshape_pool2", milestone=True), "train"
        else:                                   # dev, dev2, vlm_A, vlm_B, cnn_extra
            ids, root = sp[split], "train"
        for name in sorted(ids)[:limit]:
            for fn in ("ground_truth.json", "layout.png"):
                yield f"{root}/grid_{g}x{g}/{name}/{fn}"


def valid(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    if path.suffix == ".png":
        try:
            with Image.open(path) as im:
                im.load()
        except Exception:
            return False
    else:
        try:
            json.loads(path.read_text())
        except Exception:
            return False
    return True


def fetch(rel: str, tries: int = 5) -> str | None:
    dst = DATA_DIR / rel
    if valid(dst):
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(tries):
        try:
            with urllib.request.urlopen(f"{REPO}/{rel}", timeout=120) as r:
                dst.write_bytes(r.read())
            if valid(dst):
                return None
        except Exception:
            pass
    return rel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "model_train", *POOL2, "test2"], required=True)
    ap.add_argument("--grids", type=int, nargs="+", default=[4, 8, 12, 16])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    sp = json.loads(SPLITS_FILE.read_text())
    check_disjoint(sp)
    todo = list(jobs(sp, args.split, args.grids, args.limit))
    with ThreadPoolExecutor(args.workers) as ex:
        failed = [r for r in ex.map(fetch, todo) if r]
    print(f"{args.split}: {len(todo) - len(failed)}/{len(todo)} files ready in {DATA_DIR}")
    if failed:
        print("FAILED:", *failed[:10], sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()

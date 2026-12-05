"""Train the seam CNN on data/seams_train.npz (model-train puzzles only).
10% of the PUZZLES are held out for validation inside this script (never dev/test).

Usage: .venv/bin/python train_seamnet.py --epochs 6
Saves models/seamnet.pt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from jigsaw.edge_model import SeamNet, device, to_tensor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()
    torch.manual_seed(0)
    data = np.load("data/seams_train.npz")
    X, y, pz = data["X"], data["y"].astype(np.float32), data["puzzle"]
    rng = np.random.default_rng(0)
    val_puzzles = set(rng.choice(pz.max() + 1, (pz.max() + 1) // 10, replace=False).tolist())
    is_val = np.isin(pz, list(val_puzzles))
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    print(f"train {len(tr)} patches, validation {len(va)} patches (from {len(val_puzzles)} held-out puzzles)")
    dev = device()
    model = SeamNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(args.epochs):
        model.train(); t0 = time.time()
        perm = rng.permutation(tr)
        for k in range(0, len(perm) - args.batch + 1, args.batch):
            b = perm[k:k + args.batch]
            xb = to_tensor(X[b], dev)
            if rng.random() < 0.5:                      # flip top/bottom: seams look the same
                xb = xb.flip(2)
            loss = lossf(model(xb), torch.from_numpy(y[b]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval(); correct = 0; vloss = 0.0
        with torch.no_grad():
            for k in range(0, len(va), 4096):
                b = va[k:k + 4096]
                lg = model(to_tensor(X[b], dev))
                yt = torch.from_numpy(y[b]).to(dev)
                vloss += lossf(lg, yt).item() * len(b)
                correct += ((lg > 0).float() == yt).sum().item()
        print(f"epoch {ep + 1}: last train loss {loss.item():.4f} | val loss {vloss / len(va):.4f} "
              f"val acc {correct / len(va):.4f} | {time.time() - t0:.0f}s", flush=True)
    Path("models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "models/seamnet.pt")
    print("saved models/seamnet.pt")


if __name__ == "__main__":
    main()

"""Learned edge score: a small CNN that looks at a seam patch and says 'fits' or not.

Input: (64, 24, 3) seam patch (left half = piece i's edge, right half = piece j's edge,
tabs filled into holes). Output: one logit (higher = more likely a true neighbour).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .jigshape import Parsed
from .seams import seam_patches


class SeamNet(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU())
        self.net = nn.Sequential(block(3, width), nn.MaxPool2d(2),            # 32 x 12
                                 block(width, 2 * width), nn.MaxPool2d(2),    # 16 x 6
                                 block(2 * width, 4 * width),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * width, 1))

    def forward(self, x):            # x: (B, 3, 64, 24) floats in [0, 1]
        return self.net(x).squeeze(1)


def to_tensor(X: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(X).to(device).permute(0, 3, 1, 2).float().div_(255.0)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(path: str = "models/seamnet.pt") -> SeamNet:
    m = SeamNet()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(device()).eval()


@torch.no_grad()
def learned_costs(p: Parsed, model: SeamNet, D_shape: np.ndarray, batch: int = 4096) -> np.ndarray:
    """Cost matrix like pair_costs_shaped, but from the network: cost = -log P(fits).
    Only shape-compatible pairs (finite in D_shape) are scored; the rest stay inf."""
    dev = next(model.parameters()).device
    out = np.full_like(D_shape, np.inf)
    for d in (0, 1):
        pairs = np.argwhere(np.isfinite(D_shape[d]))
        for k in range(0, len(pairs), batch):
            pb = pairs[k:k + batch]
            X = seam_patches(p, pb, d)
            K, H, W, C = X.shape
            X = X.reshape(K, H // 2, 2, W // 2, 2, C).mean(axis=(2, 4)).astype(np.uint8)
            logit = model(to_tensor(X, dev)).float().cpu().numpy()
            out[d, pb[:, 0], pb[:, 1]] = np.logaddexp(0, -logit)     # -log sigmoid(logit)
    return out

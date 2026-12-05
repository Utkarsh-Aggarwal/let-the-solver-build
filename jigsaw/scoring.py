"""Step 2-3: score how well every pair of pieces fits, in every direction.

Output convention: D has shape (2, N, N)
    D[0, i, j] = cost of putting piece j directly RIGHT of piece i
    D[1, i, j] = cost of putting piece j directly BELOW piece i
Low cost = good fit. D[d, i, i] = inf (a piece can't touch itself).
"Below" is computed by transposing the pieces so bottom edges become right edges.
"""
from __future__ import annotations

import numpy as np

# Gallagher (2012) adds these dummy gradients so the covariance is never singular
# (e.g. a perfectly flat blue sky edge).
_DUMMY = np.array([[0, 0, 0], [1, 1, 1], [-1, -1, -1], [0, 0, 1], [0, 1, 0],
                   [1, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)


def _ssd_lr(A: np.ndarray) -> np.ndarray:
    """v1: raw boundary difference = sum of squared colour differences across the seam."""
    right = A[:, :, -1, :]   # (N, P, 3) right edge column of each piece
    left = A[:, :, 0, :]     # (N, P, 3) left edge column
    diff = right[:, None] - left[None, :]           # (N, N, P, 3)
    return np.einsum("ijpc,ijpc->ij", diff, diff)


def _inv_cov(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and inverse covariance of gradient samples G (N, P, 3), with dummy regularisers."""
    N = G.shape[0]
    Gd = np.concatenate([G, np.broadcast_to(_DUMMY, (N, *_DUMMY.shape))], axis=1)
    mu = G.mean(axis=1)                                     # (N, 3)
    X = Gd - Gd.mean(axis=1, keepdims=True)
    S = np.einsum("npa,npb->nab", X, X) / (Gd.shape[1] - 1)  # (N, 3, 3)
    return mu, np.linalg.inv(S)


def _mgc_lr(A: np.ndarray) -> np.ndarray:
    """v2: Mahalanobis Gradient Compatibility (Gallagher, CVPR 2012).

    Idea: look at how colour changes as we approach piece i's right edge
    (the gradient). Predict that the step across the seam into piece j should
    look like those gradients. Measure the surprise (Mahalanobis distance).
    Do the same from piece j's side, and add both.
    """
    right, right2 = A[:, :, -1, :], A[:, :, -2, :]
    left, left2 = A[:, :, 0, :], A[:, :, 1, :]
    mu_i, Si = _inv_cov(right - right2)   # gradient profile at i's right edge
    mu_j, Sj = _inv_cov(left - left2)     # gradient profile at j's left edge (pointing left)
    G = left[None, :] - right[:, None]    # (N, N, P, 3): step across seam, i -> j
    d1 = G - mu_i[:, None, None, :]
    d2 = -G - mu_j[None, :, None, :]
    D_lr = np.einsum("ijpa,iab,ijpb->ij", d1, Si, d1)
    D_rl = np.einsum("ijpa,jab,ijpb->ij", d2, Sj, d2)
    return D_lr + D_rl


def pair_costs(pieces: np.ndarray, method: str = "mgc") -> np.ndarray:
    A = pieces.astype(np.float64)
    fn = {"ssd": _ssd_lr, "mgc": _mgc_lr}[method]
    D = np.stack([fn(A), fn(A.transpose(0, 2, 1, 3))])
    idx = np.arange(A.shape[0])
    D[:, idx, idx] = np.inf
    return D


def normalise(D: np.ndarray) -> np.ndarray:
    """v3: turn raw costs into confidence-aware costs.

    Divide each cost by the second-best option available to either piece.
    A value well below 1 means "clearly better than the runner-up" (confident);
    near 1 means "a near tie" (unsure).
    """
    row2 = np.sort(D, axis=2)[:, :, 1]   # 2nd best partner for i in direction d
    col2 = np.sort(D, axis=1)[:, 1, :]   # 2nd best partner for j in direction d
    denom = np.minimum(row2[:, :, None], col2[:, None, :]) + 1e-9
    return D / denom


def best_buddies(D: np.ndarray) -> np.ndarray:
    """bb[d, i, j] = True if j is i's best partner in direction d AND i is j's best partner back."""
    N = D.shape[1]
    bb = np.zeros_like(D, dtype=bool)
    for d in range(2):
        fwd = D[d].argmin(axis=1)   # best j for each i
        bwd = D[d].argmin(axis=0)   # best i for each j
        i = np.arange(N)
        mutual = bwd[fwd] == i
        bb[d, i[mutual], fwd[mutual]] = True
    return bb

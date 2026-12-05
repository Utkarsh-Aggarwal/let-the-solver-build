"""Test images. For now: colour photos bundled with scikit-image (offline).
Later: swap in the MIT (Cho et al. 2010) / Pomeranz et al. 2011 sets via a folder.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SKIMAGE_NAMES = ["astronaut", "chelsea", "coffee", "rocket", "retina",
                 "hubble_deep_field", "immunohistochemistry"]


def load_images(folder: str | None = None) -> dict[str, np.ndarray]:
    if folder:
        out = {}
        for p in sorted(Path(folder).iterdir()):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                out[p.stem] = np.asarray(Image.open(p).convert("RGB"))
        return out
    from skimage import data
    return {n: getattr(data, n)() for n in SKIMAGE_NAMES}

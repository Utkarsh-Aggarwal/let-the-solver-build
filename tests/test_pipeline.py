"""Day-1 tests for the never-crash ladder (jigsaw/pipeline.py).

- E01-style fuzz: garbage and perturbed inputs must give a valid answer, never an exception.
- Smoke: 8 golden dev puzzles (2 per size, solved before and after the MGC row fix) must
  stay exactly solved. Uses DEV data only (never test). Whole file runs in about 1-2 minutes.
"""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from jigsaw.jigshape import evaluate_jigshape, load_gt
from jigsaw.pipeline import solve_one, validate_answer
from jigsaw.render_jigshape import RenderConfig, render

DATA = Path("data/jigshape/train")
GOLDEN = [(4, "DIV8K_0270"), (4, "Unsplash_Xaje8s7H9Cw"),
          (8, "DIV8K_0270"), (8, "Unsplash_Xaje8s7H9Cw"),
          (12, "DIV8K_0270"), (12, "Unsplash_ZNvTykT8djM"),
          (16, "DIV8K_0270"), (16, "Unsplash_a2tgpyd64FI")]


def _photo(h=600, w=600, seed=0):
    """Smooth synthetic photo (gradients + blobs) so colour matching has signal."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    img = np.stack([np.sin(6 * x + c) * 0.5 + 0.5 * np.cos(5 * y * (c + 1)) for c in range(3)], -1)
    img += rng.normal(0, 0.02, img.shape)
    return (np.clip((img + 1) / 2.5, 0, 1) * 255).astype(np.uint8)


# ------------------------------------------------------------------ fuzz (garbage in)
def _garbage(tmp_path):
    rng = np.random.default_rng(1)
    out = {}
    p = tmp_path / "noise.png"; Image.fromarray(rng.integers(0, 256, (700, 700, 3), dtype=np.uint8)).save(p); out["noise"] = p
    p = tmp_path / "allbg.png"; Image.new("RGB", (700, 700), (240, 240, 240)).save(p); out["all_background"] = p
    p = tmp_path / "tiny.png"; Image.new("RGB", (1, 1)).save(p); out["1x1"] = p
    good = tmp_path / "good.png"
    lay, _ = render(_photo(), RenderConfig(rows=4, cols=4)); lay.save(good)
    p = tmp_path / "trunc.png"; p.write_bytes(good.read_bytes()[:5000]); out["truncated"] = p
    p = tmp_path / "wrongsize.png"; lay.resize((300, 900)).save(p); out["wrong_size"] = p
    out["missing_file"] = tmp_path / "does_not_exist.png"
    return out


@pytest.mark.parametrize("rows", [4, 8])
def test_garbage_never_crashes(tmp_path, rows):
    for name, path in _garbage(tmp_path).items():
        g, info = solve_one(path, rows, time_limit=30)
        assert validate_answer(g, rows, rows), (name, info)
        assert info["sec"] < 45, (name, info)


@pytest.mark.parametrize("var", [{"bg": (255, 255, 255)}, {"jpeg_quality": 90},
                                 {"noise_sigma": 3}, {"scale": 0.75}])
def test_perturbed_layouts_never_crash(tmp_path, var):
    """The 4 perturbations that crashed the old reader (stress test)."""
    lay, _ = render(_photo(seed=2), RenderConfig(rows=4, cols=4, **var))
    p = tmp_path / ("x.jpg" if "jpeg_quality" in var else "x.png")
    lay.save(p)
    g, info = solve_one(p, 4, time_limit=60)
    assert validate_answer(g, 4, 4), info
    assert info["rung"] != "L4", info          # a real reading, not the identity fallback


def test_rectangular_never_crashes(tmp_path):
    lay, _ = render(_photo(seed=3), RenderConfig(rows=4, cols=6))
    p = tmp_path / "r.png"; lay.save(p)
    g, info = solve_one(p, 4, 6, time_limit=60)
    assert validate_answer(g, 4, 6), info


# ------------------------------------------------------------------ smoke (golden dev)
@pytest.mark.parametrize("n,name", GOLDEN)
def test_golden_dev_stays_solved(n, name):
    d = DATA / f"grid_{n}x{n}" / name
    if not (d / "layout.png").exists():
        pytest.skip("dev data not downloaded (python fetch_data.py --split dev)")
    g, info = solve_one(d / "layout.png", n)
    assert info["rung"] == "L1", info
    assert evaluate_jigshape(g, load_gt(d))["exact"] == 1.0, info

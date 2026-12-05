import numpy as np

from jigsaw.metrics import adjacency, evaluate, per_piece
from jigsaw.puzzle import make_puzzle, render


def _img(h=120, w=160):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_pieces_are_shuffled_and_cover_image():
    pz = make_puzzle(_img(), 4, 4, piece_size=10, seed=1)
    assert pz.pieces.shape == (16, 10, 10, 3)
    assert sorted(pz.truth.tolist()) == list(range(16))
    assert not np.array_equal(pz.truth, np.arange(16))


def test_render_of_correct_grid_rebuilds_image():
    from jigsaw.puzzle import fit_image
    img = _img()
    pz = make_puzzle(img, 3, 5, piece_size=8, seed=2)
    assert np.array_equal(render(pz.pieces, pz.solved_grid()), fit_image(img, 3, 5, 8))


def test_oracle_scores_perfect():
    pz = make_puzzle(_img(), 4, 6, piece_size=8, seed=3)
    m = evaluate(pz.solved_grid(), pz)
    assert m == {"exact": 1.0, "per_piece": 1.0, "adjacency": 1.0}


def test_shifted_solution_keeps_most_adjacency_but_loses_per_piece():
    pz = make_puzzle(_img(), 4, 4, piece_size=8, seed=4)
    g = np.roll(pz.solved_grid(), 1, axis=1)   # move every column right by one (wrap)
    assert per_piece(g, pz) == 0.0
    # 4 rows x 3 horizontal pairs: 2 of 3 per row survive; all 12 vertical pairs survive
    assert np.isclose(adjacency(g, pz), (8 + 12) / 24)


def test_single_swap():
    pz = make_puzzle(_img(), 4, 4, piece_size=8, seed=5)
    g = pz.solved_grid().copy()
    g[0, 0], g[3, 3] = g[3, 3], g[0, 0]
    assert per_piece(g, pz) == 14 / 16
    assert evaluate(g, pz)["exact"] == 0.0


def test_slide_moves_chunk_and_keeps_permutation():
    from jigsaw.refine import slide
    g = np.arange(16).reshape(4, 4)
    left_half = [(r, c) for r in range(4) for c in range(2)]
    out = slide(g, left_half, 0, 2)          # swap halves
    assert sorted(out.ravel().tolist()) == list(range(16))
    assert np.array_equal(out[:, 2:], g[:, :2]) and np.array_equal(out[:, :2], g[:, 2:])
    assert slide(g, left_half, 0, 3) is None  # would fall off the grid

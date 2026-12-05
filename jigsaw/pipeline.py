"""Never-crash solving ladder: every input gets a valid answer within a time limit.

    from jigsaw.pipeline import solve_one
    grid, info = solve_one("layout.png", rows, cols)

Rungs, tried in order until one returns a valid answer:
  L1  JigShape reader + full solver (today's default; identical answers on clean inputs)
  L2  robust reader + full solver (messy inputs: other backgrounds, JPEG, noise, scale)
  L3  whichever reading worked + beam search only (fast, no repair / CP)
  L4  identity order (pieces left in ID order) -- always valid
L1 is skipped when its reading fails a health check (impossible border counts), because the
JigShape reader can misread messy inputs without crashing.
"""
from __future__ import annotations

import signal
import time
from contextlib import contextmanager

import numpy as np


class _Timeout(Exception):
    pass


@contextmanager
def _time_limit(sec: float | None):
    """SIGALRM-based limit (Unix, main thread). No-op if sec is None or not available."""
    if not sec or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _raise(*_):
        raise _Timeout(f"over {sec:.0f}s")
    old = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, sec)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def validate_answer(grid, rows: int, cols: int) -> bool:
    """A valid answer is a rows x cols grid holding each piece id 0..N-1 exactly once."""
    try:
        g = np.asarray(grid)
        return g.shape == (rows, cols) and np.array_equal(np.sort(g.ravel()), np.arange(rows * cols))
    except Exception:
        return False


def reading_is_healthy(p, rows: int, cols: int) -> bool:
    """Flat edges must appear exactly where the border needs them: `cols` pieces flat on top,
    `cols` on bottom, `rows` on left, `rows` on right. Uncertain edges (masks) are allowed."""
    from .jigshape import FLAT
    if len(p.bodies) != rows * cols:
        return False
    if p.valid.mean() < 0.5:                              # piece bodies are mostly background:
        return False                                      # nothing was really read (e.g. blank image)
    M = p.masks if p.masks is not None else (1 << p.edges)
    can_flat = (M & 1) > 0
    sure_flat = (p.edges == FLAT) & (M == 1)
    need = [cols, rows, cols, rows]                       # top, right, bottom, left
    return all(sure_flat[:, s].sum() <= need[s] <= can_flat[:, s].sum() for s in range(4))


def solve_one(path, rows: int, cols: int | None = None, time_limit: float = 120.0,
              width: int = 500, cost_fn=None):
    """Returns (grid, info). info = {'rung', 'errors', 'sec'}. Never raises."""
    cols = cols or rows
    t0, errors, parsed = time.perf_counter(), [], None

    def left():
        return max(time_limit - (time.perf_counter() - t0), 1.0)

    # L1: JigShape reader + full solver (square grids only)
    if rows == cols:
        try:
            with _time_limit(left()):
                from .jigshape import parse_layout, solve
                p = parse_layout(path, rows)
                parsed = p
                if not reading_is_healthy(p, rows, cols):
                    raise ValueError("L1 reading failed health check")
                g = solve(p, width, cost_fn=cost_fn)
            if validate_answer(g, rows, cols):
                return g, {"rung": "L1", "errors": errors, "sec": time.perf_counter() - t0}
            errors.append("L1 invalid answer")
        except BaseException as e:            # includes _Timeout; never let anything escape
            if isinstance(e, KeyboardInterrupt):
                raise
            errors.append(f"L1 {type(e).__name__}: {e}")
    # L2: robust reader + full solver
    try:
        with _time_limit(left()):
            from .robust_reader import parse_any, solve_any
            p = parse_any(path, rows, cols)
            parsed = p
            g = solve_any(p, width=width, cost_fn=cost_fn)
        if validate_answer(g, rows, cols):
            return g, {"rung": "L2", "errors": errors, "sec": time.perf_counter() - t0}
        errors.append("L2 invalid answer")
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        errors.append(f"L2 {type(e).__name__}: {e}")
    # L3: beam only, on whichever reading we have
    if parsed is not None:
        try:
            with _time_limit(min(left(), 30.0)):
                from .jigshape import allowed_positions, beam_solve, pair_costs_shaped
                D = pair_costs_shaped(parsed)
                g = beam_solve(D, allowed_positions(parsed), rows, min(width, 100), cols=cols)
            if validate_answer(g, rows, cols):
                return g, {"rung": "L3", "errors": errors, "sec": time.perf_counter() - t0}
            errors.append("L3 invalid answer")
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt):
                raise
            errors.append(f"L3 {type(e).__name__}: {e}")
    # L4: identity
    return (np.arange(rows * cols).reshape(rows, cols),
            {"rung": "L4", "errors": errors, "sec": time.perf_counter() - t0})

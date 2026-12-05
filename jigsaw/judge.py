"""Step 6: ask a judge (Claude) about the few spots where the maths is unsure.

For each doubtful cell we build a "fill the hole" question:
  * image 1: the assembled puzzle around the cell, with that cell blanked out
  * image 2: 2-4 candidate pieces labelled A, B, C, D (current piece + best alternatives)
The judge picks a letter. If it picks a different piece than the current one,
we swap the two pieces.

A judge is any function  judge(question) -> chosen index (or None to abstain).
  * oracle_judge : uses the answer key (upper bound: the best a judge could do)
  * random_judge : picks at random (lower bound)
  * ClaudeJudge  : asks Claude through the Anthropic API
"""
from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from .refine import _cost_at


@dataclass
class Question:
    cell: int                    # flat cell index of the hole
    current: int                 # piece currently in the hole
    candidates: list[int]        # piece ids shown to the judge (shuffled order)
    context_png: bytes = b""     # puzzle around the hole
    options_png: bytes = b""     # labelled candidates
    meta: dict = field(default_factory=dict)


def doubtful_cells(Dn: np.ndarray, grid: np.ndarray, k: int) -> list[int]:
    """Cells whose current piece fits worst relative to the best alternative.

    doubt = (cost of the current piece here) - (cost of the best other piece here).
    Positive means some other piece would fit this hole better: suspicious.
    """
    t = _cost_at(np.where(np.isfinite(Dn), Dn, 1e6), grid)
    flat = grid.ravel()
    here = t[np.arange(flat.size), flat]
    t2 = t.copy()
    t2[np.arange(flat.size), flat] = np.inf
    doubt = here - t2.min(axis=1)
    return [int(x) for x in np.argsort(-doubt)[:k]]


def _png(arr: np.ndarray, scale: int) -> bytes:
    im = Image.fromarray(arr).resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def build_question(pieces, grid, Dn, cell, n_cand=4, radius=2, scale=4, rng=None) -> Question:
    rng = rng or np.random.default_rng(0)
    R, C = grid.shape
    P = pieces.shape[1]
    r, c = divmod(cell, C)
    cur = int(grid[r, c])

    # candidates: current piece + the alternatives that fit this hole best
    t = _cost_at(np.where(np.isfinite(Dn), Dn, 1e6), grid)[cell]
    t[cur] = np.inf
    alts = [int(p) for p in np.argsort(t)[:n_cand - 1]]
    cands = [cur] + alts
    rng.shuffle(cands)               # so the current piece isn't always "A"

    # context crop: (2*radius+1)^2 cells around the hole, hole painted grey with a red frame
    r0, r1 = max(r - radius, 0), min(r + radius + 1, R)
    c0, c1 = max(c - radius, 0), min(c + radius + 1, C)
    ctx = np.zeros(((r1 - r0) * P, (c1 - c0) * P, 3), dtype=np.uint8)
    for rr in range(r0, r1):
        for cc in range(c0, c1):
            tile = pieces[grid[rr, cc]] if (rr, cc) != (r, c) else np.full((P, P, 3), 128, np.uint8)
            ctx[(rr - r0) * P:(rr - r0 + 1) * P, (cc - c0) * P:(cc - c0 + 1) * P] = tile
    ctx_im = Image.fromarray(ctx).resize((ctx.shape[1] * scale, ctx.shape[0] * scale), Image.NEAREST)
    d = ImageDraw.Draw(ctx_im)
    hy, hx = (r - r0) * P * scale, (c - c0) * P * scale
    d.rectangle([hx, hy, hx + P * scale - 1, hy + P * scale - 1], outline=(255, 0, 0), width=3)
    buf = io.BytesIO()
    ctx_im.save(buf, format="PNG")

    # options strip: each candidate enlarged, with its letter above it
    S, gap, top = P * scale, 16, 28
    strip = Image.new("RGB", (len(cands) * (S + gap) + gap, S + top + gap), "white")
    dd = ImageDraw.Draw(strip)
    for i, p in enumerate(cands):
        x = gap + i * (S + gap)
        strip.paste(Image.fromarray(pieces[p]).resize((S, S), Image.NEAREST), (x, top))
        dd.text((x + S // 2 - 4, 6), "ABCD"[i], fill=(0, 0, 0))
    buf2 = io.BytesIO()
    strip.save(buf2, format="PNG")

    return Question(cell=cell, current=cur, candidates=cands,
                    context_png=buf.getvalue(), options_png=buf2.getvalue())


def apply_choice(grid: np.ndarray, q: Question, choice: int | None) -> bool:
    """Swap the chosen piece into the hole. Returns True if the grid changed."""
    if choice is None:
        return False
    new = q.candidates[choice]
    if new == q.current:
        return False
    flat = grid.ravel()
    other = int(np.flatnonzero(flat == new)[0])
    flat[q.cell], flat[other] = flat[other], flat[q.cell]
    return True


def run_judge(pieces, grid, Dn, judge, budget=10, n_cand=4, seed=0, log=None):
    """Ask about the `budget` most doubtful cells, one at a time, updating the grid."""
    g = grid.copy()
    rng = np.random.default_rng(seed)
    asked = set()
    for _ in range(budget):
        cells = [x for x in doubtful_cells(Dn, g, budget + len(asked)) if x not in asked]
        if not cells:
            break
        q = build_question(pieces, g, Dn, cells[0], n_cand=n_cand, rng=rng)
        asked.add(q.cell)
        choice = judge(q)
        changed = apply_choice(g, q, choice)
        if log is not None:
            log.append({"cell": q.cell, "current": q.current, "candidates": q.candidates,
                        "choice": choice, "changed": changed, "q": q})
    return g


# ---------------------------------------------------------------- judges
def make_oracle_judge(truth: np.ndarray):
    """Cheating judge: knows the answer key. Picks the true piece if it is a candidate."""
    def judge(q: Question):
        for i, p in enumerate(q.candidates):
            if truth[p] == q.cell:
                return i
        return q.candidates.index(q.current)   # true piece not offered: keep current
    return judge


def make_random_judge(seed=0):
    rng = np.random.default_rng(seed)
    return lambda q: int(rng.integers(len(q.candidates)))


PROMPT = (
    "You are helping solve a jigsaw puzzle made of square pieces cut from one photo.\n"
    "Image 1 shows part of the assembled puzzle. One cell is missing: it is grey with a red frame.\n"
    "Image 2 shows candidate pieces labelled {letters}.\n"
    "Which candidate belongs in the grey hole? Check that colours, edges, lines and textures "
    "continue smoothly across all four sides of the hole into its neighbours.\n"
    "Finish your reply with a line of the form: ANSWER: <letter>"
)


class ClaudeJudge:
    """Asks Claude. Needs credentials (ANTHROPIC_API_KEY or `ant auth login`)."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium"):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def __call__(self, q: Question):
        letters = "ABCD"[:len(q.candidates)]
        img = lambda b: {"type": "image", "source": {
            "type": "base64", "media_type": "image/png",
            "data": base64.standard_b64encode(b).decode()}}
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": [
                img(q.context_png), img(q.options_png),
                {"type": "text", "text": PROMPT.format(letters=", ".join(letters))},
            ]}],
        )
        self.calls += 1
        self.input_tokens += resp.usage.input_tokens
        self.output_tokens += resp.usage.output_tokens
        if resp.stop_reason == "refusal":
            return None
        text = "".join(b.text for b in resp.content if b.type == "text")
        m = re.findall(r"ANSWER:\s*([A-D])", text)
        return letters.index(m[-1]) if m and m[-1] in letters else None


class OllamaJudge:
    """Asks a local vision model through Ollama (free, runs on the Mac). Default: qwen3.5:9b."""

    def __init__(self, model: str = "qwen3.5:9b", host: str = "http://localhost:11434",
                 think: bool = False):
        self.model, self.host, self.think = model, host, think
        self.calls, self.seconds = 0, 0.0

    def __call__(self, q: Question):
        import json
        import time
        import urllib.request
        letters = "ABCD"[:len(q.candidates)]
        body = {
            "model": self.model, "stream": False, "think": self.think,
            "options": {"temperature": 0},
            "messages": [{"role": "user",
                          "content": PROMPT.format(letters=", ".join(letters)),
                          "images": [base64.standard_b64encode(q.context_png).decode(),
                                     base64.standard_b64encode(q.options_png).decode()]}],
        }
        t0 = time.perf_counter()
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            text = json.loads(r.read())["message"]["content"]
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        m = re.findall(r"ANSWER:\s*\**\s*([A-D])", text)
        return letters.index(m[-1]) if m and m[-1] in letters else None

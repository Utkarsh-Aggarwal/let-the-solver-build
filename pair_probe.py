"""Pair-fit probe: does Qwen2.5-VL-3B judge LOCAL fit of two JigShape pieces?

For each anchor piece and direction (right, below) with a true neighbour, candidates =
true neighbour + the 3 lowest-MGC WRONG shape-compatible pieces (4 per set). Each
candidate is rendered as the two pieces (with tabs) composited in the proposed relative
position; the VLM scores P(Yes) from next-token logits (Yes vs No).

    python pair_probe.py --split vlm_A --grids 4 8 --n 20 --prompts v1 v2 --out results/pair_probe/A
    python pair_probe.py --split vlm_B --grids 4 8 --n 30 --prompts v1 --w 0.5 --out results/pair_probe/B
    python pair_probe.py --split vlm_A --grids 4 --n 2 --no-vlm --out /tmp/x     # local smoke test

Only vlm_A / vlm_B are allowed (asserted against fetch_data._sets). vlm_B: run ONCE, frozen settings.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

import fetch_data
from jigsaw.jigshape import load_gt, pair_costs_shaped, parse_layout

DATA = fetch_data.DATA_DIR / "train"
NWRONG = 3
PROMPTS = {
    "v1": ("The image shows two jigsaw puzzle pieces, placed so that piece B is {where} piece A. "
           "If they are true neighbours in the original photo, the picture content continues smoothly "
           "across the joint (colours, edges and textures line up). Do these two pieces fit together at this "
           "joint, as in the original photo? Answer Yes or No."),
    "v2": ("Look at the joint between the two jigsaw pieces (B is {where} A). Does the image content "
           "(lines, colours, textures) continue seamlessly across it, so the two pieces were next to each other "
           "in the original photo? Answer with one word: Yes or No."),
    "v3": ("Are these two jigsaw pieces cut from the same photo and adjacent to each other, with B {where} A? "
           "Check whether the colours and objects are continuous across the joint between them. Answer Yes or No."),
    "v4": ("Is the picture continuous across the joint between piece A and piece B (B is {where} A), "
           "with no sudden change of colour, brightness or content at the joint? Answer Yes or No."),
}


def check_split(split: str, names: list[str]) -> None:
    assert split in ("vlm_A", "vlm_B"), f"pair probe may only use vlm_A / vlm_B, got {split}"
    sp = json.loads(fetch_data.SPLITS_FILE.read_text())
    fetch_data.check_disjoint(sp)
    S = fetch_data._sets(sp)
    assert set(names) <= S[split], "names not in split"
    for k, v in S.items():
        if k != split:
            assert not (set(names) & v), f"LEAK: {split} photos overlap {k}"


def candidate_sets(p, D, gt, d: int, rng=None):
    """Yield (anchor i, [true j, wrong...]) for direction d (0 right, 1 below). Skips sets without
    a finite true cost or without NWRONG finite wrong candidates (counted in `skipped`)."""
    at = {tuple(v): int(k) for k, v in gt["id_to_position"].items()}
    dr, dc = (0, 1) if d == 0 else (1, 0)
    out, skipped = [], 0
    for (r, c), i in sorted(at.items()):
        if (r + dr, c + dc) not in at:
            continue
        j = at[(r + dr, c + dc)]
        row = D[d, i].copy()
        if not np.isfinite(row[j]):
            skipped += 1; continue
        row[j] = np.inf
        wrong = [int(w) for w in np.argsort(row)[:NWRONG] if np.isfinite(row[w])]
        if len(wrong) < NWRONG:
            skipped += 1; continue
        out.append((i, [j] + wrong))
    return out, skipped


def compose(p, i: int, j: int, d: int, up: int = 2) -> Image.Image:
    """Pieces i and j (incl. tabs) in the proposed relative position; j right of / below i."""
    S, m = p.S, p.margin
    F = S + 2 * m
    H, W = (F, S + F) if d == 0 else (S + F, F)
    can = np.full((H, W, 3), 240, np.uint8)
    for k, (pid, off) in enumerate(((i, 0), (j, S))):
        y, x = (0, off) if d == 0 else (off, 0)
        fg = p.full_fg[pid]
        can[y:y + F, x:x + F][fg] = p.full[pid][fg]
    im = Image.fromarray(can)
    return im.resize((im.width * up, im.height * up), Image.BICUBIC)


class Scorer:
    def __init__(self, model="Qwen/Qwen2.5-VL-3B-Instruct"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        assert torch.cuda.is_available(), "NO CUDA: refusing to run"
        self.torch = torch
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model, torch_dtype=torch.float16, device_map="cuda").eval()
        self.proc = AutoProcessor.from_pretrained(model)
        self.proc.tokenizer.padding_side = "left"
        tok = self.proc.tokenizer
        self.yes = tok.encode("Yes", add_special_tokens=False)[0]
        self.no = tok.encode("No", add_special_tokens=False)[0]

    def logit_diff(self, imgs, prompt: str) -> list[float]:
        """logit(Yes) - logit(No) at the answer position; P(Yes) = sigmoid of this."""
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text] * len(imgs), images=imgs, return_tensors="pt", padding=True).to("cuda")
        with self.torch.no_grad():
            lg = self.model(**inp).logits[:, -1, :].float()
        return (lg[:, self.yes] - lg[:, self.no]).cpu().tolist()


# ------------------------------------------------------------------ metrics
def rank1(scores: np.ndarray) -> np.ndarray:
    """scores (K,4), column 0 = true, higher = better. Returns per-set credit (ties share)."""
    t = scores[:, :1]
    better = (scores[:, 1:] > t).sum(1)
    ties = (scores[:, 1:] == t).sum(1)
    return np.where(better > 0, 0.0, 1.0 / (1 + ties))


def auc(scores: np.ndarray) -> float:
    t = scores[:, :1]
    return float(((t > scores[:, 1:]) + 0.5 * (t == scores[:, 1:])).mean())


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: boolean per-set hits (strict). Exact two-sided binomial on discordant pairs."""
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n = n10 + n01
    if n == 0:
        return dict(a_only=0, b_only=0, p=1.0)
    k = min(n10, n01)
    p = min(1.0, 2 * sum(math.comb(n, x) for x in range(k + 1)) / 2 ** n)
    return dict(a_only=n10, b_only=n01, p=p)


def summarize(recs: list[dict], prompt: str, w: float | None) -> dict:
    mg = np.array([r["mgc"] for r in recs]); vl = np.array([r["vlm"][prompt] for r in recs], float)
    ok = np.isfinite(vl).all(1)          # fp16 occasionally gives NaN logits: drop those sets (counted)
    n_bad = int((~ok).sum()); mg, vl = mg[ok], vl[ok]
    recs = [r for r, o in zip(recs, ok) if o]
    sets = len(recs)
    out = dict(sets=sets, dropped_nan_sets=n_bad, puzzles=len({r["puzzle"] for r in recs}), chance=0.25,
               mgc_rank1=float(rank1(-mg).mean()), vlm_rank1=float(rank1(vl).mean()),
               mgc_auc=auc(-mg), vlm_auc=auc(vl))
    out["mcnemar_vlm_vs_mgc"] = mcnemar(rank1(vl) == 1.0, rank1(-mg) == 1.0)
    if w is not None:
        cs = comb(mg, vl, w)
        out["comb_w"] = w; out["comb_rank1"] = float(rank1(cs).mean()); out["comb_auc"] = auc(cs)
    return out


def comb(mg: np.ndarray, vl: np.ndarray, w: float) -> np.ndarray:
    """VLM logit-diff minus w * (MGC cost above the set minimum). Higher = better. (MGC costs are ~1e3-1e5, so w is small.)"""
    return vl - w * (mg - mg.min(1, keepdims=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--grids", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--n", type=int, default=20, help="puzzles per grid (seeded sample)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompts", nargs="+", default=["v1"])
    ap.add_argument("--w", type=float, default=None, help="combined-score weight (chosen on vlm_A only)")
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--save-imgs", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert set(a.grids) <= {4, 8}, "design: grids 4 and 8 only"
    sp = json.loads(fetch_data.SPLITS_FILE.read_text())
    pool = sorted(sp[a.split]) if a.split in ("vlm_A", "vlm_B") else []
    names = list(np.random.default_rng(a.seed).permutation(pool)[:a.n])
    check_split(a.split, names)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sc = None if a.no_vlm else Scorer()
    t0 = time.time(); res = {}
    for g in a.grids:
        recs, skipped, nimg = [], 0, 0
        for name in names:
            d = DATA / f"grid_{g}x{g}" / name
            if not (d / "layout.png").exists():
                print("missing", d, flush=True); continue
            p = parse_layout(d / "layout.png", g); gt = load_gt(d)
            D = pair_costs_shaped(p)
            for dd in (0, 1):
                sets, sk = candidate_sets(p, D, gt, dd); skipped += sk
                for i, cands in sets:
                    rec = dict(puzzle=name, d=dd, anchor=i, cands=cands,
                               mgc=[float(D[dd, i, j]) for j in cands], vlm={})
                    if sc:
                        imgs = [compose(p, i, j, dd) for j in cands]
                        if a.save_imgs and nimg < a.save_imgs:
                            for k, im in enumerate(imgs):
                                im.save(out / f"ex_{g}_{name}_{dd}_{i}_{'T' if k == 0 else 'W'}{k}.png")
                            nimg += 1
                        where = "to the right of" if dd == 0 else "directly below"
                        for pr in a.prompts:
                            rec["vlm"][pr] = sc.logit_diff(imgs, PROMPTS[pr].format(where=where))
                    recs.append(rec)
            print(f"{g}x{g} {name}: {len(recs)} sets  {time.time() - t0:.0f}s", flush=True)
        r = dict(grid=g, skipped_sets=skipped, mgc_only=None)
        if recs:
            mg = np.array([x["mgc"] for x in recs])
            r["mgc_rank1_all"] = float(rank1(-mg).mean()); r["sets"] = len(recs)
            r["puzzles"] = len({x["puzzle"] for x in recs})
            if sc:
                r["by_prompt"] = {pr: summarize(recs, pr, a.w) for pr in a.prompts}
                if a.split == "vlm_A":      # dev: sweep the combination weight
                    r["w_sweep"] = {}
                    for pr in a.prompts:
                        vl = np.array([x["vlm"][pr] for x in recs], float); ok = np.isfinite(vl).all(1)
                        r["w_sweep"][pr] = {str(w): float(rank1(comb(mg[ok], vl[ok], w)).mean())
                                            for w in (0, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)}
        res[str(g)] = dict(summary=r, records=recs)
        print(json.dumps(r, indent=1), flush=True)
    res["_meta"] = dict(split=a.split, n=a.n, seed=a.seed, prompts={k: PROMPTS[k] for k in a.prompts},
                        w=a.w, seconds=time.time() - t0, names=[str(x) for x in names])
    (out / "results.json").write_text(json.dumps(res))
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

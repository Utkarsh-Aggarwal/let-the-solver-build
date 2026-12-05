"""Print markdown tables for results/pair_probe/{A,A2,B}/results.json (numbers only; no new analysis)."""
import json, sys
import pair_probe as pp
from pathlib import Path

for tag in sys.argv[1:]:
    f = Path(f"results/pair_probe/{tag}/results.json")
    r = json.loads(f.read_text()); m = r["_meta"]
    print(f"\n### {tag}: split {m['split']}, n={m['n']} puzzles/grid, seed {m['seed']}, {m['seconds']:.0f}s, prompts {list(m['prompts'])}")
    print("| grid | prompt | puzzles | sets | skipped | NaN-dropped | chance | MGC rank-1 | VLM rank-1 | MGC AUC | VLM AUC | McNemar VLM-only / MGC-only | p |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in ("4", "8"):
        if g not in r: continue
        s = r[g]["summary"]
        recs = r[g]["records"]
        for pr in m["prompts"]:
            v = pp.summarize(recs, pr, m.get("w"))   # recomputed from the saved per-candidate scores (NaN sets dropped)
            mc = v["mcnemar_vlm_vs_mgc"]
            print(f"| {g}x{g} | {pr} | {v['puzzles']} | {v['sets']} | {s['skipped_sets']} | {v['dropped_nan_sets']} | 0.25 | {v['mgc_rank1']:.3f} | {v['vlm_rank1']:.3f} | {v['mgc_auc']:.3f} | {v['vlm_auc']:.3f} | {mc['a_only']} / {mc['b_only']} | {mc['p']:.2g} |")
            if "comb_w" in v:
                print(f"|  | {pr} combined (w={v['comb_w']}) | | | | | | rank-1 {v['comb_rank1']:.3f} | | AUC {v['comb_auc']:.3f} | | | |")

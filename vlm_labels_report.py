"""Build results.json + tables from a records.jsonl written by vlm_labels_eval.py.
    python vlm_labels_report.py results/vlm_labels/B/records.jsonl results/vlm_labels/B"""
import json, sys
from pathlib import Path
import numpy as np
from vlm_labels_eval import summarize

recs = [json.loads(l) for l in open(sys.argv[1])]
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
S = summarize(recs)
fails = {}
for r in recs:
    if "error" in r:
        fails.setdefault(f"{r['grid']}x{r['grid']}|{r['variant']}", []).append(r["photo"])
orc = {}
for r in recs:
    if "oracle_exact" in r:
        orc.setdefault(f"{r['grid']}x{r['grid']}|{r['variant']}", []).append(r["oracle_exact"])
(out / "results.json").write_text(json.dumps(dict(cells=S, parse_failures={k: len(v) for k, v in fails.items()},
    oracle_exact={k: float(np.mean(v)) for k, v in orc.items()}), indent=1))
def tab(filter_):
    L = ["| grid | variant | reader | n | label acc | all IDs right | solver exact | s/puzzle | fallback | McNemar vs OCR (reader-only / OCR-only right, p) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in S.items():
        if not filter_(k): continue
        g, v = k.split("|")
        for rn, m in e.items():
            if rn == "_errors": continue
            ex = "" if m["exact"] is None else f"{m['exact']:.2f}"
            mc = m.get("mcnemar_vs_ocr"); mcs = f"{mc['only_reader_right']}/{mc['only_ocr_right']}, p={mc['p']:.3f}" if mc else ""
            L.append(f"| {g} | {v} | {rn} | {m['n']} | {m['label_acc']:.3f} | {m['all_correct']:.2f} | {ex} | {m['secs']:.1f} | {m['fallback']:.2f} | {mcs} |")
    return "\n".join(L)
(out / "tables.md").write_text("## Shuffled display order\n\n" + tab(lambda k: "noreg" not in k) +
    "\n\n## No-regression (display order = ID order)\n\n" + tab(lambda k: "noreg" in k) +
    "\n\nOracle (true IDs given) solver exact: " + json.dumps({k: round(float(np.mean(v)), 2) for k, v in orc.items()}) +
    "\n\nLayouts the shared piece finder could not parse (excluded from the cell): " + json.dumps({k: len(v) for k, v in fails.items()}) + "\n")
print((out / "tables.md").read_text())

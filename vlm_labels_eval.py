"""VLM job 1: read printed piece IDs (OCR vs Qwen2.5-VL vs combined) and measure end-to-end effect.

    python vlm_labels_eval.py --split vlm_A --grids 4 8 --n 50 --out results/vlm_labels/A [--no-vlm] [--no-solve]

Photos are rebuilt from the 8x8 JigShape layouts (piece bodies at ground-truth positions, tabs filled
from neighbours), then re-rendered with random display order and label stress variants.
Only splits vlm_A / vlm_B are allowed.
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from jigsaw.jigshape import evaluate_jigshape, load_gt, parse_layout
from jigsaw.label_readers import OCRReader, VLMReader, combine
from jigsaw.labels import find_pieces, label_crops, make_consistent, reindex
from jigsaw.render_jigshape import RenderConfig, render
from jigsaw.robust_reader import parse_any, solve_any

DATA = Path("data/jigshape/train/grid_8x8")
VARIANTS = {   # name -> RenderConfig overrides
    "clean": {},
    "jpeg70_noise4": dict(jpeg_quality=70, noise_sigma=4.0),
    "lowcontrast": dict(label_color=(170, 170, 170), bg=(255, 255, 255)),
    "small_label": dict(label_scale=0.7, jpeg_quality=85),
}
NOREG = {"clean": {}, "jpeg70_noise4": dict(jpeg_quality=70, noise_sigma=4.0)}


def rebuild_photo(d: Path) -> np.ndarray:
    p = parse_layout(d / "layout.png", 8)
    gt = load_gt(d)
    S, m = 128, p.margin
    canvas = np.zeros((8 * S + 2 * m, 8 * S + 2 * m, 3), np.uint8)
    for pid, (r, c) in gt["id_to_position"].items():
        pid = int(pid)
        sl = (slice(r * S, r * S + S + 2 * m), slice(c * S, c * S + S + 2 * m))
        canvas[sl][p.full_fg[pid]] = p.full[pid][p.full_fg[pid]]
    return canvas[m:m + 8 * S, m:m + 8 * S]


def true_ids_from_gt(gt) -> list:
    N = gt["n_pieces"]
    slot_to_id = {v: int(k) for k, v in gt["display_slot"].items()}
    return [slot_to_id[i] for i in range(N)]


def metrics(ids, true):
    ids, true = np.asarray(ids), np.asarray(true)
    return float((ids == true).mean()), bool((ids == true).all())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["vlm_A", "vlm_B"])
    ap.add_argument("--grids", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--no-solve", action="store_true")
    ap.add_argument("--prompt", default="v1")
    ap.add_argument("--conf-thr", type=float, default=0.9)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--noreg", action="store_true", help="also run display_order='id' no-regression renders")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--solve-max-grid", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"; tmp.mkdir(exist_ok=True)
    names = sorted(json.loads(Path("data/splits.json").read_text())[a.split])[:a.n]
    ocr = OCRReader(gpu=a.gpu)
    vlm = None if a.no_vlm else VLMReader(prompt=a.prompt)
    jobs = [(v, "shuffled", cfg) for v, cfg in VARIANTS.items() if v in a.variants]
    if a.noreg:
        jobs += [(f"noreg_{v}", "id", cfg) for v, cfg in NOREG.items()]
    recs, solve_cache = [], {}
    logf = out / "records.jsonl"; logf.write_text("")
    for ni, name in enumerate(names):
        photo = rebuild_photo(DATA / name)
        for g in a.grids:
            for vname, order, over in jobs:
                cfg = RenderConfig(rows=g, cols=g, display_order=order, **over)
                seed = zlib.crc32(f"{name}|{g}|{vname}".encode())
                lay, gt = render(photo, cfg, seed=seed)
                path = tmp / "x.png"; lay.save(path)
                true = true_ids_from_gt(gt); N = g * g
                rec = dict(photo=name, grid=g, variant=vname, order=order, n=N, readers={})
                try:
                    t0 = time.time()
                    info = find_pieces(path, g, g)
                    crops, side = label_crops(info)
                    t_crop = time.time() - t0
                    rec["label_side"] = side; rec["crops_found"] = sum(c is not None for c in crops)
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"; recs.append(rec)
                    logf.open("a").write(json.dumps(rec) + "\n"); continue
                r_o, c_o, t_o = ocr.read(crops)
                R = {"ocr": (r_o, c_o, t_crop + t_o)}
                if vlm:
                    rows, secs, raw = vlm.read_rows(crops, g, g)
                    flat = [(x if rows[i // g] is not None else "") for i in range(N)
                            for x in [rows[i // g][i % g] if rows[i // g] is not None else ""]]
                    R["vlm"] = (flat, [0.7 if f else 0.0 for f in flat], t_crop + sum(secs))
                    r_c, c_c, used = combine(r_o, c_o, rows, g, g, conf_thr=a.conf_thr)
                    R["combined"] = (r_c, c_c, t_crop + t_o + sum(secs[u] for u in used))
                    rec["vlm_raw_bad_rows"] = [i for i, r in enumerate(rows) if r is None]
                    rec["combined_rows_used"] = used
                    rec["vlm_raw_sample"] = raw[:1]
                rec["true_ids"] = true
                reads_all = dict(R)
                need_solve = (not a.no_solve) and g <= a.solve_max_grid
                if need_solve:
                    p = parse_any(path, g, g)
                    gtsolve = gt
                R["reading_order"] = ([str(i) for i in range(N)], [1.0] * N, 0.0)
                for rn, (reads, confs, secs_) in R.items():
                    if rn == "reading_order":
                        ids, flag = list(range(N)), "assumed"
                    else:
                        ids, flag = make_consistent(reads, confs)
                    acc, allok = metrics(ids, true)
                    raw_acc = float(np.mean([r == str(t) for r, t in zip(reads, true)]))
                    d = dict(ids=ids, flag=flag, label_acc=acc, raw_label_acc=raw_acc, all_correct=allok,
                             secs=secs_, changed_vs_reading_order=bool(ids != list(range(N))))
                    if need_solve:
                        key = (name, g, vname, tuple(ids))
                        if key not in solve_cache:
                            t = time.time()
                            grid = solve_any(reindex(p, ids))
                            ev = evaluate_jigshape(grid, gtsolve)
                            solve_cache[key] = dict(exact=ev["exact"], per_piece=ev["per_piece"], solve_s=time.time() - t)
                        d.update(solve_cache[key])
                    rec["readers"][rn] = d
                if need_solve:       # ceiling: solver given the TRUE ids
                    key = (name, g, vname, tuple(true))
                    if key not in solve_cache:
                        grid = solve_any(reindex(p, true)); ev = evaluate_jigshape(grid, gt)
                        solve_cache[key] = dict(exact=ev["exact"], per_piece=ev["per_piece"], solve_s=0)
                    rec["oracle_exact"] = solve_cache[key]["exact"]
                recs.append(rec)
                logf.open("a").write(json.dumps(rec) + "\n")
        print(f"{ni + 1}/{len(names)} {name}", flush=True)
    (out / "results.json").write_text(json.dumps(summarize(recs), indent=1))
    write_report(out, recs, a)


def summarize(recs):
    from scipy.stats import binomtest
    cells = {}
    for r in recs:
        if "error" in r:
            cells.setdefault((r["grid"], r["variant"]), {}).setdefault("_errors", 0)
            cells[(r["grid"], r["variant"])]["_errors"] += 1; continue
        for rn, d in r["readers"].items():
            c = cells.setdefault((r["grid"], r["variant"]), {}).setdefault(rn, [])
            c.append(d)
    out = {}
    for (g, v), rd in cells.items():
        e = {}
        for rn, ds in rd.items():
            if rn == "_errors":
                e["_errors"] = ds; continue
            e[rn] = dict(n=len(ds), label_acc=float(np.mean([d["label_acc"] for d in ds])),
                         raw_label_acc=float(np.mean([d["raw_label_acc"] for d in ds])),
                         all_correct=float(np.mean([d["all_correct"] for d in ds])),
                         exact=(float(np.mean([d["exact"] for d in ds])) if "exact" in ds[0] else None),
                         secs=float(np.mean([d["secs"] for d in ds])),
                         fallback=float(np.mean([d["flag"] == "fallback" for d in ds])),
                         changed=float(np.mean([d["changed_vs_reading_order"] for d in ds])))
        # McNemar exact vs OCR on all-IDs-correct
        for rn in ("vlm", "combined"):
            if rn in rd and "ocr" in rd:
                a_ = [d["all_correct"] for d in rd["ocr"]]; b_ = [d["all_correct"] for d in rd[rn]]
                b01 = sum((not x) and y for x, y in zip(a_, b_)); b10 = sum(x and (not y) for x, y in zip(a_, b_))
                e[rn]["mcnemar_vs_ocr"] = dict(only_reader_right=b01, only_ocr_right=b10,
                                               p=(binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0))
        out[f"{g}x{g}|{v}"] = e
    return out


def write_report(out, recs, a):
    s = summarize(recs)
    L = [f"# VLM label reading ({a.split})", "", f"photos n={a.n}, grids {a.grids}", "",
         "| grid | variant | reader | n | label acc | all IDs right | solver exact | s/puzzle | fallback | IDs differ from reading order |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in s.items():
        for rn, m in e.items():
            if rn == "_errors":
                L.append(f"| {k} | | ERRORS (render/parse failed) | {m} | | | | | |"); continue
            ex = "" if m["exact"] is None else f"{m['exact']:.2f}"
            L.append(f"| {k.replace('|', ' | ')} | {rn} | {m['n']} | {m['label_acc']:.3f} | {m['all_correct']:.2f} | {ex} | {m['secs']:.1f} | {m['fallback']:.2f} | {m['changed']:.2f} |")
    (out / "table.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()

# Pair-fit probe: can Qwen2.5-VL-3B judge LOCAL fit of two JigShape pieces?

Code: `pair_probe.py` (run), `pair_probe_report.py` (tables). Raw per-candidate scores: `results/pair_probe/{A,A2,B}/results.json` (+ `log.txt`). Kaggle T4 jobs: `pair-probe-a1`, `pair-probe-a2`, `pair-probe-b1`.

## Setup
- Splits: prompt development ONLY on `vlm_A` (12 puzzles per grid, seeded sample, seed 0); final measurement ONLY on `vlm_B` (30 puzzles per grid, seed 0), run once with frozen settings. Code asserts the split is vlm_A/vlm_B and disjoint from all other splits (`fetch_data._sets`, `check_disjoint`). Grids 4x4 and 8x8.
- Candidate sets: for each anchor and direction (right, below) with a true neighbour: the true neighbour plus the 3 lowest-MGC WRONG pieces with finite cost in `pair_costs_shaped` (shape-compatible). 4 candidates per set; chance rank-1 = 0.25. Sets with fewer than 3 finite wrong candidates are skipped (4x4 only: 34 of 720 sets on vlm_B).
- Rendering (identical for every candidate): the two pieces with their tabs (foreground pixels only) pasted in the proposed relative position on a grey background, 2x bicubic upscale. For a true pair the tab pixels of one piece fill the other's hole seamlessly.
- VLM: Qwen2.5-VL-3B-Instruct fp16, one image + prompt, score = logit(Yes) - logit(No) at the answer position (monotone in P(Yes); AUC/rank use it directly). Four candidates are batched.
- Prompt choice (on vlm_A only, by rank-1/AUC): v1 0.18-0.19, v2 0.30-0.32, v3 0.15, v4 0.20-0.24 rank-1 (see A, A2 below). v2 was frozen. v2 text: "Look at the joint between the two jigsaw pieces (B is {to the right of | directly below} A). Does the image content (lines, colours, textures) continue seamlessly across it, so the two pieces were next to each other in the original photo? Answer with one word: Yes or No."
- Combined score: VLM logit-diff minus w * (MGC cost above the set minimum). On vlm_A every w >= 1e-3 plateaus at the MGC-only value; w = 1e-3 was fixed from vlm_A before the B run.
- Metrics: rank-1 = true neighbour strictly best of 4 (ties share credit); AUC = P(true scores above a given wrong candidate), averaged over the 3 pairs per set; McNemar exact two-sided on per-set strict rank-1 hits. fp16 occasionally returned NaN logits; sets with any NaN are dropped from VLM metrics (and from the MGC column in the same table so the sets match): 0 sets at 4x4, 1 at 8x8 on vlm_B.

## Final result: vlm_B (frozen, run once)
| grid | puzzles | sets | chance | MGC rank-1 | VLM rank-1 | MGC AUC | VLM AUC | McNemar: VLM-only wins / MGC-only wins | p |
|---|---|---|---|---|---|---|---|---|---|
| 4x4 | 30 | 686 | 0.25 | 1.000 | 0.348 | 1.000 | 0.593 | 0 / 461 | 3e-139 |
| 8x8 | 30 | 3359 | 0.25 | 0.995 | 0.310 | 0.997 | 0.554 | 2 / 2383 | < 1e-300 |

Combined (MGC + w * VLM, w = 1e-3 from vlm_A): rank-1 1.000 (4x4), 0.995 (8x8) = identical to MGC alone to 3 decimals.

## Development (vlm_A, prompts compared; not a measurement)
| split/run | grid | prompt | sets | VLM rank-1 | VLM AUC | MGC rank-1 |
|---|---|---|---|---|---|---|
| A | 4x4 | v1 | 273 | 0.184 | 0.417 | 1.000 |
| A | 4x4 | v2 | 273 | 0.317 | 0.549 | 1.000 |
| A | 8x8 | v1 | 1341 | 0.193 | 0.435 | 0.989 |
| A | 8x8 | v2 | 1341 | 0.298 | 0.551 | 0.989 |
| A2 | 4x4 | v3 | 136 | 0.150 | 0.322 | 1.000 |
| A2 | 4x4 | v4 | 136 | 0.200 | 0.412 | 1.000 |
| A2 | 8x8 | v3 | 669 | 0.147 | 0.359 | 0.984 |
| A2 | 8x8 | v4 | 669 | 0.243 | 0.498 | 0.984 |
(A2 used 6 of the 12 vlm_A puzzles; the code that produced run A had no NaN dropping, the table recomputes it from the saved scores.)

## Interpretation
- On this task the 3B VLM is close to chance as a local-fit judge: rank-1 0.31-0.35 vs 0.25 chance, AUC 0.55-0.59 vs 0.50. It is slightly better than chance (and above chance on 4x4 and 8x8 consistently across vlm_A and vlm_B), but far from useful. MGC, a classical colour-continuity statistic, is at 99.5-100% rank-1 on the same sets, and the VLM wins on only 0 and 2 sets where MGC loses. Adding the VLM to MGC changes nothing (weight chosen on vlm_A).
- So for this model the failure on whole puzzles is NOT only global construction: the model's local perception of seam continuity is already near chance. This does not show that larger VLMs fail locally; it is evidence for one 3B model and one prompt family.
- The VLM score is nearly flat: logit-diff values sit around -0.4 to -0.6 with standard deviation about 0.2 on vlm_A, i.e. the model answers "No" with almost the same confidence regardless of candidate. Three of the four development prompts were below chance on vlm_A (v1, v3, v4), which indicates sensitivity to wording, and v2 was chosen as the best of four on only 12 vlm_A puzzles, so v2's vlm_B advantage over chance is a small effect that the frozen run happened to confirm.

## Caveats
- One model (3B), four prompts, fixed 2x rendering; a larger VLM, fine-tuning, or a different rendering (e.g. only the seam strip magnified) could behave differently. Not tested.
- Hard negatives are chosen by MGC (top-3 wrong by MGC cost), which makes the MGC rank-1 here slightly pessimistic relative to its all-candidate rate and the sets harder than random wrong pieces. MGC cannot lose by selection effects in its favour; the VLM is not adversarially selected against.
- The composite shows tab/hole shape matching (the same for all candidates by construction, since all are shape-compatible), but tab pixels carry content from the true neighbour in the true pair; a model could in principle exploit this, MGC does not use it. Neither appears to matter for the VLM result.
- 30 puzzles per grid on vlm_B (a seeded subset of 150, cost cap); sets within a puzzle are correlated, so the McNemar p-values overstate independence (the effect is large, so the conclusion does not hinge on them). Anchor sets skipped: 34/720 at 4x4 (too few shape-compatible wrong candidates), 0 at 8x8.
- fp16 NaN logits in <0.2% of sets (dropped, counts in table). Wall time of the vlm_B job: 5391 s on a T4 (~1.5 h), v2 only.

# Milestone test run (solver frozen at git tag freeze-2026-11-08, run once, 2026-11-08)

Settings: rowmask=auto, search=v1, beam width 500, JigShape reader. Scores only; failure names not saved.

## Official JigShape eval set (HF 'validation', 250 puzzles/grid; same set as JigShape paper Tables 4-5)

| grid | EM % [95% Wilson CI] | PA % | AA % | SC % |
|---|---|---|---|---|
| 4x4 | 99.2 [97.1, 99.8] | 99.6 | 99.5 | 99.6 |
| 8x8 | 97.6 [94.9, 98.9] | 99.0 | 99.0 | 99.6 |
| 12x12 | 95.2 [91.8, 97.2] | 98.6 | 98.6 | 99.6 |
| 16x16 | 91.2 [87.0, 94.1] | 95.6 | 95.8 | 99.6 |

## Locked 20% holdout of our pool2 photos (test2, 214 puzzles/grid, never seen before)

| grid | EM % [95% Wilson CI] | PA % | AA % | SC % |
|---|---|---|---|---|
| 4x4 | 100.0 [98.2, 100.0] | 100.0 | 100.0 | 100.0 |
| 8x8 | 98.6 [96.0, 99.5] | 99.5 | 99.4 | 99.5 |
| 12x12 | 96.7 [93.4, 98.4] | 98.7 | 98.6 | 99.5 |
| 16x16 | 92.1 [87.7, 95.0] | 95.5 | 95.7 | 99.1 |

dev / dev2 EM for reference: 99/99/96/92 and 100/99.3/94/91.3 -> no drop on unseen data (no sign of overfitting).
JigShape paper best EM: 90.8 / 0.4 / 0.0 / 0.0 (fine-tuned VLMs). Raw logs: results/kaggle/jigsaw-final-test*/log_*.txt


# Second milestone run: portfolio solver (search v2, jigsaw/search2.py), 2026-11-12/13

v2 = frozen v1 answer + 16-beam portfolio (+ anchored search, + CP polish); lowest total seam cost wins;
robust-reader fallback on errors. Built on dev only AFTER the first run above (no test failure names exist).
Rule N: dev fixed 4 / broke 0 (EM 99/100/97/94); dev2 fixed 3 / broke 0 (EM 100/99.3/94.0/93.3).
The eval set and test2 have now each been scored TWICE (v1, then v2). Scores only.
Raw logs: results/kaggle/jigsaw-v2-test*/log_*.txt, results/kaggle/jigsaw-v2-dev2/.

## Official JigShape eval set (250/grid)

| grid | EM % [95% Wilson CI] | PA % | AA % | SC % | s/puzzle | fallbacks |
|---|---|---|---|---|---|---|
| 4x4 | 99.2 [97.1, 99.8] | 99.6 | 99.8 | 99.9 | 0.12 | 1 |
| 8x8 | 98.0 [95.4, 99.1] | 99.0 | 99.2 | 99.8 | 1.96 | 1 |
| 12x12 | 95.2 [91.8, 97.2] | 98.6 | 98.7 | 99.8 | 7.41 | 1 |
| 16x16 | 93.6 [89.9, 96.0] | 97.5 | 97.6 | 99.8 | 21.44 | 1 |

## Locked holdout test2 (214/grid)

| grid | EM % [95% Wilson CI] | PA % | AA % | SC % | s/puzzle | fallbacks |
|---|---|---|---|---|---|---|
| 4x4 | 100.0 [98.2, 100.0] | 100.0 | 100.0 | 100.0 | 0.14 | 0 |
| 8x8 | 98.6 [96.0, 99.5] | 99.5 | 99.6 | 99.9 | 1.68 | 1 |
| 12x12 | 97.7 [94.6, 99.0] | 99.3 | 99.3 | 99.8 | 8.75 | 1 |
| 16x16 | 95.3 [91.6, 97.4] | 98.0 | 98.3 | 99.6 | 24.07 | 2 |

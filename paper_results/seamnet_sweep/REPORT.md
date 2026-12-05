# SeamNet complexity sweep (PARTIAL: 6 of 14 runs, seed 0 only)

Job cancelled at ~12 h (Kaggle cap). GPU was used (log: `cuda True`).
Train: 576 photos (model_train 8x8+16x16, cnn_extra), disjoint from dev/dev2/vlm_A/vlm_B/test/test2 (asserted).
Early stopping: 80/20 by-photo split of training photos (115 val photos). Metric: rank-1 true-neighbour rate on dev (100 photos).

| run | params | train photos | train loss | val loss | best epoch | rank-1 8x8 | rank-1 16x16 |
|---|---|---|---|---|---|---|---|
| MGC (hand-crafted, no training) | 0 | - | - | - | - | **97.6** | **95.1** |
| width 32, 10% data | 288k | 47 | 0.088 | 0.120 | 8 | 94.4 | 88.8 |
| width 32, 25% data | 288k | 116 | 0.092 | 0.097 | 7 | 95.4 | 90.9 |
| width 32, 50% data | 288k | 231 | 0.076 | 0.086 | 7 | 95.7 | 91.7 |
| width 32, 100% data | 288k | 461 | 0.066 | 0.072 | 7 | 96.4 | 93.0 |
| width 8, 100% data | 18k | 461 | 0.095 | 0.096 | 8 | 94.6 | 89.1 |
| width 16, 100% data | 73k | 461 | 0.077 | 0.077 | 7 | 95.9 | 92.0 |

Findings (one seed: no error bars; treat small differences as noise):
1. SeamNet never beats MGC (best 96.4/93.0 vs 97.6/95.1). Final method keeps MGC; SeamNet reported as a negative result.
2. No overfitting: train/val loss gap small (<=0.03), best epoch 7-8 of 8 -> under-trained / data-limited, not overfit.
3. More data helps monotonically (16x16: 88.8 -> 90.9 -> 91.7 -> 93.0); curve not flat at 461 photos.
4. More capacity helps (18k -> 73k -> 288k: 89.1 -> 92.0 -> 93.0). Width 64 run not reached.
Missing: width 64, seed 1 (all). Why slow: each dev ranking pass took ~1.8 h (CPU-side seam cutting on
57k pairs per 16x16 puzzle x 200 puzzles); training itself took 3-17 min per run.

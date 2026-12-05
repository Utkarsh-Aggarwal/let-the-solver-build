# Reading the printed piece IDs with a VLM (vs plain OCR)

## Setup
- Problem: our readers assume piece IDs follow display reading order. If IDs are shuffled, the solver scores 0.00 (baseline row "reading_order" below).
- Pipeline (`jigsaw/labels.py`, `jigsaw/label_readers.py`, `vlm_labels_eval.py`, `vlm_labels_report.py`): find pieces (same finder as `robust_reader.parse_any`), find label ink in a band below (or above) each piece's full extent without hard-coded offsets, contrast-normalise, crop. OCR = EasyOCR, digits only, one crop per label. VLM = Qwen2.5-VL-3B-Instruct (fp16, Kaggle GPU), one strip per display row, prompt asks for a JSON list of integers (an 8x8 puzzle = 8 calls). Combined = OCR first; a row goes to the VLM if any OCR confidence is under 0.9, a read is empty, out of range or duplicated. Every reader goes through a consistency step (IDs must be exactly 0..N-1: Hungarian assignment on edit distance; if hopeless, fall back to reading order and flag it). `labels.reindex` makes piece index == printed ID, then `solve_any` runs unchanged.
- Data: photos rebuilt from 8x8 JigShape layouts (`vlm_A` for development, first 30 photos; `vlm_B` for final numbers, first 50 photos, run once). Re-rendered with random display order at 4x4 and 8x8. Variants: clean; JPEG 70 + noise 4; low-contrast labels (170 grey, white bg); small labels (0.7x font, JPEG 85). Extra no-regression renders with display order = ID order. 12x12 / 16x16 were NOT run.
- Settings were fixed before the first run (prompt v1, OCR threshold 0.9). I did not tune on vlm_A (only looked at it), so vlm_B is a clean one-shot run of the same settings.
- Full tables (all rows, McNemar counts): `results/vlm_labels/B/tables.md`, `results.json`; vlm_A: `results/vlm_labels/A/`.

## Main numbers (vlm_B, shuffled display; all-IDs-right / solver exact)
| grid, variant | n | OCR | VLM | combined |
|---|---|---|---|---|
| 4x4 clean | 43 | 0.88 / 0.88 | 0.77 / 0.77 | 0.95 / 0.95 |
| 4x4 JPEG+noise | 42 | 0.05 / 0.05 | 0.62 / 0.60 | 0.64 / 0.62 |
| 4x4 low contrast | 48 | 0.90 / 0.88 | 0.58 / 0.56 | 0.94 / 0.90 |
| 4x4 small label | 43 | 0.07 / 0.07 | 0.79 / 0.74 | 0.84 / 0.79 |
| 8x8 clean | 40 | 0.55 / 0.55 | 0.55 / 0.53 | 0.82 / 0.78 |
| 8x8 JPEG+noise | 37 | 0.00 / 0.00 | 0.27 / 0.08 | 0.27 / 0.08 |
| 8x8 low contrast | 43 | 0.72 / 0.70 | 0.56 / 0.56 | 0.81 / 0.79 |
| 8x8 small label | 39 | 0.00 / 0.00 | 0.36 / 0.18 | 0.38 / 0.18 |

Reading-order baseline: 0.00 everywhere. Per-label accuracy (8x8 clean): OCR 0.972, VLM 0.920, combined 0.986. Time per puzzle: OCR 0.3-1.4 s, VLM 3.3 s (4x4) / 14 s (8x8) on a T4, combined 1.6-13.7 s. The "solver exact" ceiling when the true IDs are given is below 1.0 (e.g. 8x8 JPEG: 0.35), so end-to-end numbers are capped by the solver, not by label reading. Oracle ceilings per cell are in tables.md.

## Honest reading
- Reading labels is necessary: any reader beats the 0.00 baseline by a lot on clean/low-contrast renders.
- Does the VLM alone earn its place? Not on clean or low-contrast labels: OCR is as good or better (4x4 low contrast: OCR 0.90 vs VLM 0.58 all-right, McNemar p<0.001 for OCR; 8x8 low contrast p=0.04 for OCR; clean ties). VLM per-label errors are mostly digit slips and in 0-5% of 8x8 puzzles the VLM output was so inconsistent that the consistency step fell back to reading order (flagged).
- It clearly wins where OCR breaks: JPEG+noise and small labels (OCR all-right 0-7%; VLM 27-79%; McNemar p<=0.002 in all four cells). 
- Combined is the best or tied-best in 7 of 8 cells; vs OCR it is significantly better in 4x4 JPEG, 4x4 small, 8x8 clean (12 vs 1 discordant puzzles, p=0.003), 8x8 JPEG, 8x8 small. In low-contrast and 4x4 clean it is not significantly different from OCR (but not worse). So the VLM role is justified as a fallback for rows OCR is unsure about, not as the primary reader.
- Failure cases: 8x8 with JPEG/noise or small labels: even the best reader gets all 64 IDs right only 27-38% of the time, and one wrong ID wrecks the solve; the VLM is slow on large grids (~14 s/puzzle) and a 3B model slips on a digit in about 1 of 12 labels at 8x8.
- No-regression (display order = ID order): the right behaviour is "IDs equal reading order". Clean: VLM and combined reproduce reading order for 100% / 93-100% of puzzles but OCR only for 80-91%. With JPEG+noise, reading the labels CHANGES the IDs and hurts: VLM 4x4 changes 12% of puzzles (solver 0.79 vs 0.88 for reading order), 8x8 14% (0.26 vs 0.31); combined and OCR are much worse (OCR nearly always changes them). Conclusion: in degraded images, reading labels is a net loss when the display order is already ID order; a deployment should trust the reading order whenever a mostly-sorted read is plausible, or gate on read confidence. I did not implement/evaluate such a gate.

## Limitations
- n is below 50 in every cell (35-48): the shared piece finder (`robust_reader`/`_split_pieces`) cannot find N pieces on some photos (bright photos close to the 240 grey background), so those layouts are excluded; this removes the same difficulty for all readers but biases toward easier photos. Counts are in tables.md. 12x12/16x16 not run.
- Synthetic labels (one fixed font, one position, rendered by us). Real photos with real printed labels may differ. Photos are reconstructed from layouts (some background-coloured areas), with slightly imperfect tab pixels.
- OCR is tuned only by input scaling (checked on one puzzle); different OCR engines or a larger VLM could change the ranking. The VLM prompt was not iterated. Display-order-ID renders let a VLM guess a counting pattern, so its no-regression numbers (100%) are likely optimistic; the shuffled numbers are the honest test.
- vlm_A run used a different first-30 subset size than vlm_B; both are in results/vlm_labels/A and B. The Kaggle jobs (jigsaw-vlm-labels-a1, -b1) took ~3.5-5.5 h each, sharing the GPU quota with other jobs.

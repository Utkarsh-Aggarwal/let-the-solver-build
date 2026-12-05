## Shuffled display order

| grid | variant | reader | n | label acc | all IDs right | solver exact | s/puzzle | fallback | McNemar vs OCR (reader-only / OCR-only right, p) |
|---|---|---|---|---|---|---|---|---|---|
| 4x4 | clean | ocr | 43 | 0.972 | 0.88 | 0.88 | 0.4 | 0.00 |  |
| 4x4 | clean | vlm | 43 | 0.948 | 0.77 | 0.77 | 3.4 | 0.00 | 1/6, p=0.125 |
| 4x4 | clean | combined | 43 | 0.990 | 0.95 | 0.95 | 1.8 | 0.00 | 3/0, p=0.250 |
| 4x4 | clean | reading_order | 43 | 0.055 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 4x4 | jpeg70_noise4 | ocr | 42 | 0.643 | 0.05 | 0.05 | 0.3 | 0.00 |  |
| 4x4 | jpeg70_noise4 | vlm | 42 | 0.894 | 0.62 | 0.60 | 3.3 | 0.00 | 25/1, p=0.000 |
| 4x4 | jpeg70_noise4 | combined | 42 | 0.918 | 0.64 | 0.62 | 3.0 | 0.00 | 25/0, p=0.000 |
| 4x4 | jpeg70_noise4 | reading_order | 42 | 0.055 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 4x4 | lowcontrast | ocr | 48 | 0.983 | 0.90 | 0.88 | 0.3 | 0.00 |  |
| 4x4 | lowcontrast | vlm | 48 | 0.910 | 0.58 | 0.56 | 3.3 | 0.00 | 1/16, p=0.000 |
| 4x4 | lowcontrast | combined | 48 | 0.990 | 0.94 | 0.90 | 1.6 | 0.00 | 2/0, p=0.500 |
| 4x4 | lowcontrast | reading_order | 48 | 0.062 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 4x4 | small_label | ocr | 43 | 0.689 | 0.07 | 0.07 | 0.3 | 0.00 |  |
| 4x4 | small_label | vlm | 43 | 0.958 | 0.79 | 0.74 | 3.3 | 0.00 | 31/0, p=0.000 |
| 4x4 | small_label | combined | 43 | 0.974 | 0.84 | 0.79 | 3.3 | 0.00 | 33/0, p=0.000 |
| 4x4 | small_label | reading_order | 43 | 0.064 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 8x8 | clean | ocr | 40 | 0.972 | 0.55 | 0.55 | 1.3 | 0.00 |  |
| 8x8 | clean | vlm | 40 | 0.920 | 0.55 | 0.53 | 14.2 | 0.03 | 6/6, p=1.000 |
| 8x8 | clean | combined | 40 | 0.986 | 0.82 | 0.78 | 11.4 | 0.00 | 12/1, p=0.003 |
| 8x8 | clean | reading_order | 40 | 0.018 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 8x8 | jpeg70_noise4 | ocr | 37 | 0.459 | 0.00 | 0.00 | 1.4 | 0.00 |  |
| 8x8 | jpeg70_noise4 | vlm | 37 | 0.849 | 0.27 | 0.08 | 14.3 | 0.05 | 10/0, p=0.002 |
| 8x8 | jpeg70_noise4 | combined | 37 | 0.909 | 0.27 | 0.08 | 13.7 | 0.00 | 10/0, p=0.002 |
| 8x8 | jpeg70_noise4 | reading_order | 37 | 0.015 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 8x8 | lowcontrast | ocr | 43 | 0.980 | 0.72 | 0.70 | 1.3 | 0.00 |  |
| 8x8 | lowcontrast | vlm | 43 | 0.914 | 0.56 | 0.56 | 14.2 | 0.05 | 1/8, p=0.039 |
| 8x8 | lowcontrast | combined | 43 | 0.987 | 0.81 | 0.79 | 11.1 | 0.00 | 5/1, p=0.219 |
| 8x8 | lowcontrast | reading_order | 43 | 0.016 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 8x8 | small_label | ocr | 39 | 0.611 | 0.00 | 0.00 | 1.3 | 0.00 |  |
| 8x8 | small_label | vlm | 39 | 0.880 | 0.36 | 0.18 | 14.2 | 0.03 | 14/0, p=0.000 |
| 8x8 | small_label | combined | 39 | 0.948 | 0.38 | 0.18 | 13.5 | 0.00 | 15/0, p=0.000 |
| 8x8 | small_label | reading_order | 39 | 0.012 | 0.00 | 0.00 | 0.0 | 0.00 |  |

## No-regression (display order = ID order)

| grid | variant | reader | n | label acc | all IDs right | solver exact | s/puzzle | fallback | McNemar vs OCR (reader-only / OCR-only right, p) |
|---|---|---|---|---|---|---|---|---|---|
| 4x4 | noreg_clean | ocr | 43 | 0.984 | 0.91 | 0.91 | 0.3 | 0.00 |  |
| 4x4 | noreg_clean | vlm | 43 | 1.000 | 1.00 | 0.98 | 3.3 | 0.00 | 4/0, p=0.125 |
| 4x4 | noreg_clean | combined | 43 | 1.000 | 1.00 | 0.98 | 1.6 | 0.00 | 4/0, p=0.125 |
| 4x4 | noreg_clean | reading_order | 43 | 1.000 | 1.00 | 0.98 | 0.0 | 0.00 |  |
| 4x4 | noreg_jpeg70_noise4 | ocr | 42 | 0.665 | 0.02 | 0.02 | 0.3 | 0.00 |  |
| 4x4 | noreg_jpeg70_noise4 | vlm | 42 | 0.982 | 0.88 | 0.79 | 3.3 | 0.00 | 37/1, p=0.000 |
| 4x4 | noreg_jpeg70_noise4 | combined | 42 | 0.948 | 0.69 | 0.64 | 3.2 | 0.00 | 29/1, p=0.000 |
| 4x4 | noreg_jpeg70_noise4 | reading_order | 42 | 1.000 | 1.00 | 0.88 | 0.0 | 0.00 |  |
| 8x8 | noreg_clean | ocr | 41 | 0.975 | 0.80 | 0.78 | 1.3 | 0.00 |  |
| 8x8 | noreg_clean | vlm | 41 | 1.000 | 1.00 | 0.88 | 14.3 | 0.00 | 8/0, p=0.008 |
| 8x8 | noreg_clean | combined | 41 | 0.995 | 0.93 | 0.85 | 10.7 | 0.00 | 5/0, p=0.062 |
| 8x8 | noreg_clean | reading_order | 41 | 1.000 | 1.00 | 0.88 | 0.0 | 0.00 |  |
| 8x8 | noreg_jpeg70_noise4 | ocr | 35 | 0.450 | 0.00 | 0.00 | 1.4 | 0.00 |  |
| 8x8 | noreg_jpeg70_noise4 | vlm | 35 | 0.988 | 0.86 | 0.26 | 14.2 | 0.03 | 30/0, p=0.000 |
| 8x8 | noreg_jpeg70_noise4 | combined | 35 | 0.926 | 0.46 | 0.17 | 13.6 | 0.00 | 16/0, p=0.000 |
| 8x8 | noreg_jpeg70_noise4 | reading_order | 35 | 1.000 | 1.00 | 0.31 | 0.0 | 0.00 |  |

Oracle (true IDs given) solver exact: {"4x4|clean": 0.98, "4x4|jpeg70_noise4": 0.83, "4x4|lowcontrast": 0.94, "4x4|small_label": 0.91, "4x4|noreg_clean": 0.98, "4x4|noreg_jpeg70_noise4": 0.88, "8x8|clean": 0.9, "8x8|jpeg70_noise4": 0.35, "8x8|lowcontrast": 0.91, "8x8|small_label": 0.41, "8x8|noreg_clean": 0.88, "8x8|noreg_jpeg70_noise4": 0.31}

Layouts the shared piece finder could not parse (excluded from the cell): {"8x8|noreg_jpeg70_noise4": 15, "8x8|jpeg70_noise4": 13, "8x8|lowcontrast": 7, "8x8|clean": 10, "8x8|small_label": 11, "4x4|clean": 7, "4x4|jpeg70_noise4": 8, "4x4|small_label": 7, "4x4|noreg_clean": 7, "4x4|noreg_jpeg70_noise4": 8, "8x8|noreg_clean": 9, "4x4|lowcontrast": 2}

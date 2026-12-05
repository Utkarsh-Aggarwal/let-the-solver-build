## Shuffled display order

| grid | variant | reader | n | label acc | all IDs right | solver exact | s/puzzle | fallback | McNemar vs OCR (reader-only / OCR-only right, p) |
|---|---|---|---|---|---|---|---|---|---|
| 4x4 | clean | ocr | 25 | 0.940 | 0.76 | 0.76 | 0.6 | 0.00 |  |
| 4x4 | clean | vlm | 25 | 0.943 | 0.76 | 0.72 | 3.3 | 0.00 | 3/3, p=1.000 |
| 4x4 | clean | combined | 25 | 0.985 | 0.92 | 0.88 | 2.2 | 0.00 | 4/0, p=0.125 |
| 4x4 | clean | reading_order | 25 | 0.065 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 4x4 | jpeg70_noise4 | ocr | 25 | 0.655 | 0.08 | 0.08 | 0.3 | 0.00 |  |
| 4x4 | jpeg70_noise4 | vlm | 25 | 0.905 | 0.60 | 0.52 | 3.1 | 0.00 | 13/0, p=0.000 |
| 4x4 | jpeg70_noise4 | combined | 25 | 0.943 | 0.72 | 0.56 | 2.9 | 0.00 | 16/0, p=0.000 |
| 4x4 | jpeg70_noise4 | reading_order | 25 | 0.060 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 4x4 | lowcontrast | ocr | 30 | 0.983 | 0.87 | 0.87 | 0.3 | 0.00 |  |
| 4x4 | lowcontrast | vlm | 30 | 0.958 | 0.77 | 0.77 | 3.1 | 0.00 | 1/4, p=0.375 |
| 4x4 | lowcontrast | combined | 30 | 0.990 | 0.93 | 0.93 | 1.7 | 0.00 | 2/0, p=0.500 |
| 4x4 | lowcontrast | reading_order | 30 | 0.056 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 4x4 | small_label | ocr | 27 | 0.632 | 0.00 | 0.00 | 0.3 | 0.00 |  |
| 4x4 | small_label | vlm | 27 | 0.947 | 0.85 | 0.81 | 3.1 | 0.04 | 23/0, p=0.000 |
| 4x4 | small_label | combined | 27 | 0.968 | 0.89 | 0.85 | 3.1 | 0.00 | 24/0, p=0.000 |
| 4x4 | small_label | reading_order | 27 | 0.042 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 8x8 | clean | ocr | 22 | 0.942 | 0.41 | 0.41 | 1.2 | 0.00 |  |
| 8x8 | clean | vlm | 22 | 0.846 | 0.41 | 0.41 | 13.4 | 0.09 | 2/2, p=1.000 |
| 8x8 | clean | combined | 22 | 0.979 | 0.73 | 0.73 | 11.1 | 0.00 | 8/1, p=0.039 |
| 8x8 | clean | reading_order | 22 | 0.013 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 8x8 | jpeg70_noise4 | ocr | 22 | 0.445 | 0.00 | 0.00 | 1.3 | 0.00 |  |
| 8x8 | jpeg70_noise4 | vlm | 22 | 0.788 | 0.27 | 0.18 | 13.4 | 0.14 | 6/0, p=0.031 |
| 8x8 | jpeg70_noise4 | combined | 22 | 0.897 | 0.32 | 0.23 | 12.7 | 0.00 | 7/0, p=0.016 |
| 8x8 | jpeg70_noise4 | reading_order | 22 | 0.018 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 8x8 | lowcontrast | ocr | 30 | 0.967 | 0.57 | 0.57 | 1.2 | 0.00 |  |
| 8x8 | lowcontrast | vlm | 30 | 0.882 | 0.40 | 0.40 | 13.4 | 0.03 | 0/5, p=0.062 |
| 8x8 | lowcontrast | combined | 30 | 0.986 | 0.73 | 0.70 | 10.9 | 0.00 | 5/0, p=0.062 |
| 8x8 | lowcontrast | reading_order | 30 | 0.016 | 0.00 | 0.00 | 0.0 | 0.00 |  |
| 8x8 | small_label | ocr | 22 | 0.556 | 0.00 | 0.00 | 1.3 | 0.00 |  |
| 8x8 | small_label | vlm | 22 | 0.833 | 0.36 | 0.23 | 13.4 | 0.05 | 8/0, p=0.008 |
| 8x8 | small_label | combined | 22 | 0.912 | 0.36 | 0.23 | 12.9 | 0.00 | 8/0, p=0.008 |
| 8x8 | small_label | reading_order | 22 | 0.013 | 0.00 | 0.00 | 0.0 | 0.00 |  |

## No-regression (display order = ID order)

| grid | variant | reader | n | label acc | all IDs right | solver exact | s/puzzle | fallback | McNemar vs OCR (reader-only / OCR-only right, p) |
|---|---|---|---|---|---|---|---|---|---|
| 4x4 | noreg_clean | ocr | 26 | 0.964 | 0.85 | 0.77 | 0.3 | 0.00 |  |
| 4x4 | noreg_clean | vlm | 26 | 1.000 | 1.00 | 0.88 | 3.1 | 0.00 | 4/0, p=0.125 |
| 4x4 | noreg_clean | combined | 26 | 0.983 | 0.92 | 0.85 | 1.9 | 0.00 | 2/0, p=0.500 |
| 4x4 | noreg_clean | reading_order | 26 | 1.000 | 1.00 | 0.88 | 0.0 | 0.00 |  |
| 4x4 | noreg_jpeg70_noise4 | ocr | 24 | 0.648 | 0.08 | 0.08 | 0.3 | 0.00 |  |
| 4x4 | noreg_jpeg70_noise4 | vlm | 24 | 0.990 | 0.92 | 0.62 | 3.1 | 0.00 | 20/0, p=0.000 |
| 4x4 | noreg_jpeg70_noise4 | combined | 24 | 0.961 | 0.75 | 0.54 | 3.1 | 0.00 | 16/0, p=0.000 |
| 4x4 | noreg_jpeg70_noise4 | reading_order | 24 | 1.000 | 1.00 | 0.71 | 0.0 | 0.00 |  |
| 8x8 | noreg_clean | ocr | 21 | 0.961 | 0.57 | 0.57 | 1.2 | 0.00 |  |
| 8x8 | noreg_clean | vlm | 21 | 1.000 | 1.00 | 0.95 | 13.5 | 0.00 | 9/0, p=0.004 |
| 8x8 | noreg_clean | combined | 21 | 0.996 | 0.95 | 0.95 | 10.0 | 0.00 | 8/0, p=0.008 |
| 8x8 | noreg_clean | reading_order | 21 | 1.000 | 1.00 | 0.95 | 0.0 | 0.00 |  |
| 8x8 | noreg_jpeg70_noise4 | ocr | 21 | 0.458 | 0.00 | 0.00 | 1.3 | 0.00 |  |
| 8x8 | noreg_jpeg70_noise4 | vlm | 21 | 0.997 | 0.90 | 0.29 | 13.5 | 0.00 | 19/0, p=0.000 |
| 8x8 | noreg_jpeg70_noise4 | combined | 21 | 0.967 | 0.48 | 0.19 | 13.4 | 0.00 | 10/0, p=0.002 |
| 8x8 | noreg_jpeg70_noise4 | reading_order | 21 | 1.000 | 1.00 | 0.33 | 0.0 | 0.00 |  |

Oracle (true IDs given) solver exact: {"4x4|clean": 0.92, "4x4|jpeg70_noise4": 0.64, "4x4|lowcontrast": 0.97, "4x4|small_label": 0.85, "4x4|noreg_clean": 0.88, "4x4|noreg_jpeg70_noise4": 0.71, "8x8|clean": 0.91, "8x8|jpeg70_noise4": 0.45, "8x8|lowcontrast": 0.83, "8x8|small_label": 0.36, "8x8|noreg_clean": 0.95, "8x8|noreg_jpeg70_noise4": 0.33}

Layouts the shared piece finder could not parse (excluded from the cell): {"4x4|clean": 5, "4x4|jpeg70_noise4": 5, "4x4|noreg_clean": 4, "4x4|noreg_jpeg70_noise4": 6, "8x8|clean": 8, "8x8|jpeg70_noise4": 8, "8x8|small_label": 8, "8x8|noreg_clean": 9, "8x8|noreg_jpeg70_noise4": 9, "4x4|small_label": 3}

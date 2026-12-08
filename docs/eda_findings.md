# EDA findings (generated)

These numbers are computed directly from the downloaded HAM10000 metadata
by `scripts/run_eda.py`. Do not edit by hand.

- Images: **10015** across **7470** lesions.
- Mean images per lesion: **1.341** (maximum 6).
- Age recorded for 9958 images; 57 missing. Median 50.0 years (range 0.0–85.0).

## Class distribution

| Category | Images | % | Lesions |
|---|---|---|---|
| AKIEC | 327 | 3.27 | 228 |
| BCC | 514 | 5.13 | 327 |
| BKL | 1099 | 10.97 | 727 |
| DF | 115 | 1.15 | 73 |
| MEL | 1113 | 11.11 | 614 |
| NV | 6705 | 66.95 | 5403 |
| VASC | 142 | 1.42 | 98 |

## Implications for modelling

- The largest class (NV) has 6705 images and the smallest has 115: class-weighted loss and macro-F1 reporting are required.
- Multiple images can belong to one lesion, so random image-level splitting
  would leak lesion identity. The pipeline therefore groups by `lesion_id`.
- Age is sometimes missing; it is used only for description, never as a
  model input.

Plots: `/home/umme/DermaCheck-AI/evaluation/plots`

## Table S1: LOPO main results

| Model | Held-out plate | Mass PMAE (%) | kcal PMAE (%) | Mass CV (a) | Mass CV (b) |
|---|---|---|---|---|---|
| Swin-T RGB | P1 (125 mm) | 28.1 ± 6.6 | 41.5 ± 6.8 | 0.183 | 0.163 |
| Swin-T RGB | P2 (172 mm) | 26.7 ± 5.2 | 44.7 ± 6.8 | 0.170 | 0.169 |
| Swin-T RGB | P3 (208 mm) | 25.2 ± 7.2 | 37.0 ± 10.7 | 0.176 | 0.173 |
| Swin-T RGB | P4 (267 mm) | 43.6 ± 10.5 | 44.4 ± 10.9 | 0.239 | 0.177 |
| Swin-T RGB | P5 (150 mm) | 48.5 ± 14.7 | 53.2 ± 15.9 | 0.252 | 0.164 |
| Swin-T RGB | P6 (200 mm) | 30.2 ± 4.8 | 39.8 ± 11.6 | 0.171 | 0.168 |
| **Swin-T RGB (avg)** | **6-plate mean** | **33.7 ± 9.0** | **43.4 ± 5.1** | **0.199** | **0.169** |
| Swin-T M_V fusion | P1 (125 mm) | 21.1 ± 4.6 | 40.1 ± 8.2 | 0.128 | 0.112 |
| Swin-T M_V fusion | P2 (172 mm) | 17.8 ± 5.1 | 39.4 ± 10.6 | 0.135 | 0.138 |
| Swin-T M_V fusion | P3 (208 mm) | 18.3 ± 4.9 | 34.6 ± 10.6 | 0.122 | 0.117 |
| Swin-T M_V fusion | P4 (267 mm) | 24.5 ± 7.3 | 39.0 ± 13.0 | 0.140 | 0.118 |
| Swin-T M_V fusion | P5 (150 mm) | 21.5 ± 6.0 | 32.8 ± 7.7 | 0.128 | 0.119 |
| Swin-T M_V fusion | P6 (200 mm) | 15.5 ± 6.4 | 30.2 ± 7.8 | 0.130 | 0.124 |
| **Swin-T M_V fusion (avg)** | **6-plate mean** | **19.8 ± 2.9** | **36.0 ± 3.7** | **0.130** | **0.121** |

## Table S2: seen-plate vs LOPO

| Model | Protocol | Mass PMAE (%) | kcal PMAE (%) | Mass CV | ΔMass PMAE |
|---|---|---|---|---|---|
| Swin-T RGB | seen-plate (Table 4) | 26.7 ± 6.2 | 40.0 ± 9.1 | — | — |
| Swin-T RGB | LOPO (avg) | 33.7 | 43.4 | 0.199 | +7.0 pt (+26%) |
| Swin-T M_V fusion | seen-plate (Table 4) | 16.6 ± 3.9 | 36.3 ± 8.2 | — | — |
| Swin-T M_V fusion | LOPO (avg) | 19.8 | 36.0 | 0.130 | +3.2 pt (+19%) |

## Table S3: plate shape vs degradation

| Plate | Dimensions (mm) | Height (mm) | RGB ΔPMAE | M_V ΔPMAE | 差 (RGB−M_V LOPO) |
|---|---|---|---|---|---|
| P1 | 125 (bowl) | 61 | +1.4 | +4.5 | +7.0 |
| P2 | 172 (bowl) | 47 | +0.0 | +1.2 | +8.9 |
| P3 | 208 (bowl) | 50 | -1.5 | +1.7 | +6.9 |
| P4 | 267 (shallow plate) | 32 | +16.9 | +7.9 | +19.2 |
| P5 | 150 (shallow plate) | 23 | +21.8 | +4.8 | +27.0 |
| P6 | 200 (shallow plate) | 18 | +3.4 | -1.1 | +14.7 |

- corr(width, RGB ΔPMAE) = 0.19; corr(width, M_V ΔPMAE) = 0.22
- corr(open-area, RGB ΔPMAE) = 0.24; corr(open-area, M_V ΔPMAE) = 0.32

## Table S4: per-fold raw values

| Model | Held-out plate | Fold | Mass PMAE | kcal PMAE |
|---|---|---|---|---|
| Swin-T RGB | P1 | 0 | 16.9 | 38.7 |
| Swin-T RGB | P1 | 1 | 28.1 | 41.3 |
| Swin-T RGB | P1 | 2 | 36.3 | 54.7 |
| Swin-T RGB | P1 | 3 | 26.5 | 37.4 |
| Swin-T RGB | P1 | 4 | 32.6 | 35.7 |
| Swin-T RGB | P2 | 0 | 18.2 | 44.4 |
| Swin-T RGB | P2 | 1 | 27.0 | 54.8 |
| Swin-T RGB | P2 | 2 | 30.4 | 49.2 |
| Swin-T RGB | P2 | 3 | 24.6 | 36.6 |
| Swin-T RGB | P2 | 4 | 33.5 | 38.4 |
| Swin-T RGB | P3 | 0 | 27.6 | 35.9 |
| Swin-T RGB | P3 | 1 | 24.2 | 35.7 |
| Swin-T RGB | P3 | 2 | 30.6 | 57.0 |
| Swin-T RGB | P3 | 3 | 11.8 | 25.9 |
| Swin-T RGB | P3 | 4 | 31.9 | 30.4 |
| Swin-T RGB | P4 | 0 | 57.4 | 51.3 |
| Swin-T RGB | P4 | 1 | 42.7 | 36.9 |
| Swin-T RGB | P4 | 2 | 49.5 | 62.1 |
| Swin-T RGB | P4 | 3 | 25.5 | 39.8 |
| Swin-T RGB | P4 | 4 | 43.1 | 31.9 |
| Swin-T RGB | P5 | 0 | 23.2 | 46.2 |
| Swin-T RGB | P5 | 1 | 62.9 | 80.2 |
| Swin-T RGB | P5 | 2 | 61.2 | 59.1 |
| Swin-T RGB | P5 | 3 | 53.8 | 32.6 |
| Swin-T RGB | P5 | 4 | 41.5 | 48.0 |
| Swin-T RGB | P6 | 0 | 30.6 | 39.9 |
| Swin-T RGB | P6 | 1 | 26.2 | 29.3 |
| Swin-T RGB | P6 | 2 | 39.3 | 61.8 |
| Swin-T RGB | P6 | 3 | 27.2 | 36.5 |
| Swin-T RGB | P6 | 4 | 27.5 | 31.5 |
| Swin-T M_V fusion | P1 | 0 | 21.0 | 38.7 |
| Swin-T M_V fusion | P1 | 1 | 23.6 | 36.8 |
| Swin-T M_V fusion | P1 | 2 | 28.4 | 55.6 |
| Swin-T M_V fusion | P1 | 3 | 15.5 | 31.5 |
| Swin-T M_V fusion | P1 | 4 | 17.2 | 38.1 |
| Swin-T M_V fusion | P2 | 0 | 20.8 | 44.3 |
| Swin-T M_V fusion | P2 | 1 | 10.5 | 36.0 |
| Swin-T M_V fusion | P2 | 2 | 22.8 | 47.6 |
| Swin-T M_V fusion | P2 | 3 | 22.1 | 48.9 |
| Swin-T M_V fusion | P2 | 4 | 13.0 | 20.2 |
| Swin-T M_V fusion | P3 | 0 | 24.6 | 38.8 |
| Swin-T M_V fusion | P3 | 1 | 18.8 | 29.7 |
| Swin-T M_V fusion | P3 | 2 | 18.9 | 48.1 |
| Swin-T M_V fusion | P3 | 3 | 9.4 | 39.7 |
| Swin-T M_V fusion | P3 | 4 | 20.1 | 16.9 |
| Swin-T M_V fusion | P4 | 0 | 34.7 | 44.1 |
| Swin-T M_V fusion | P4 | 1 | 17.1 | 26.7 |
| Swin-T M_V fusion | P4 | 2 | 31.9 | 59.7 |
| Swin-T M_V fusion | P4 | 3 | 20.6 | 40.5 |
| Swin-T M_V fusion | P4 | 4 | 18.0 | 23.8 |
| Swin-T M_V fusion | P5 | 0 | 29.2 | 43.6 |
| Swin-T M_V fusion | P5 | 1 | 23.4 | 37.6 |
| Swin-T M_V fusion | P5 | 2 | 13.7 | 34.7 |
| Swin-T M_V fusion | P5 | 3 | 25.7 | 23.7 |
| Swin-T M_V fusion | P5 | 4 | 15.4 | 24.2 |
| Swin-T M_V fusion | P6 | 0 | 8.6 | 39.0 |
| Swin-T M_V fusion | P6 | 1 | 10.6 | 32.8 |
| Swin-T M_V fusion | P6 | 2 | 21.3 | 28.9 |
| Swin-T M_V fusion | P6 | 3 | 24.8 | 16.1 |
| Swin-T M_V fusion | P6 | 4 | 12.2 | 34.3 |

## Table S5: V/leak sanity check (M_V is per-image)

M_V is computed from each plate's own depth (not a 6-plate average), so the 6→5-plate V recomputation does not apply. We instead assert the held-out plate never enters training.

| Held-out plate | held-plate captures in train (all folds/conds) | leak? |
|---|---|---|
| P1 | 0 | PASS |
| P2 | 0 | PASS |
| P3 | 0 | PASS |
| P4 | 0 | PASS |
| P5 | 0 | PASS |
| P6 | 0 | PASS |

all_leak_free = True
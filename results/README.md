# Results

Raw outputs behind every table and figure in the paper (ACM MM Asia 2026) and its
supplementary material. Model checkpoints are not included. Every number in the
result tables can be recomputed from this directory and the released labels (`configs/nutrition/camera_ready/`):

```bash
python3 scripts/verify_paper_tables.py
```

The script is read-only, needs only the Python standard library, and prints each table in the paper's row order.

## Evaluation sets

| Set | N | Composition |
|---|--:|---|
| Fixed-camera plate-variation subset | 600 | 25 dishes × 4 portion-size levels × 6 plates (100 image sets) |
| Broad evaluation set | 1,259 | the 600 above + 495 handheld plate-variation captures + 164 ingredient-removal captures |

Ground truth: `configs/nutrition/camera_ready/`. CV is the population standard deviation divided by the mean over the six plates of an image set, averaged over image sets.

## Table 3: zero-shot MLLMs (`mllm_zero_shot/`)

| Directory | Model |
|---|---|
| `qwen27b/` | `Qwen/Qwen3.5-27B` |
| `internvl38b/` | `OpenGVLab/InternVL3_5-38B-Instruct` |
| `gemma31b/` | `google/gemma-4-31B-it` |

Each directory holds:

- `raw_outputs.jsonl`: the raw generated text for every capture and prompting condition.
- `predictions.jsonl`: parsed food-mass and energy predictions (6,340 rows = 1,585 captures × 4 conditions).
- `metrics_plate_uniform_fixed/`: CV and fixed-camera PMAE (`metrics_summary.jsonl`), per-image-set values (`metrics_by_cell.jsonl`), and the filter metadata, computed by `benchmarks/mllm_zero_shot/scripts/metrics.py` from `predictions.jsonl` with the camera-ready labels.
- `predictions_menu_without_seasonings.jsonl`: all predictions (6,340 rows) of the inference run on `configs/mllm_manifests/manifest_menu_without_seasonings/`, whose prompts omit seasoning names for the ingredient-removal captures (supplementary Sec. C). Table 3 uses only its 656 rows for the 164 ingredient-removal captures (× 4 conditions); all other rows of the broad set come from `predictions.jsonl`.

Labels: both PMAE columns are computed from `configs/nutrition/camera_ready/labels_by_capture.jsonl`; each handheld capture carries the label of its fixed-camera capture. The CV columns come from `metrics_summary.jsonl` and do not depend on labels.

Prompting conditions: `no_prior` = RGB, `menu_only` = +Menu, `volume_only` = +V+, `menu_volume` = +Menu+V+.
The inference manifests are `configs/mllm_manifests/manifest/` (uniform-leftover captures) and `configs/mllm_manifests/manifest_menu_without_seasonings/` (ingredient-removal captures).

## Table 4: supervised nutrition estimation (`nutrition_estimation/`)

| Row | Directory and config |
|---|---|
| InceptionV3 (RGB) | `inceptionv3_rgb` |
| ResNet-50 (RGB) | `resnet50_rgb` |
| ConvNeXt-T (RGB) | `convnext_t_rgb` |
| Swin-T (RGB) | `swin_t_rgb` |
| Nutrition5k early fusion (RGB-D) | `nutrition5k_rgbd` |
| ResNet fusion (RGB-D) | `resnet50_rgbd_fusion` |
| Swin-T fusion (RGB-D) | `swin_t_rgbd_fusion` |
| OmniFood8K adaptation (RGB + predicted depth) | `omnifood8k_pseudo_depth` |
| ResNet V+ fusion (RGB + V+) | `resnet50_mv_fusion` |
| Swin-T V+ fusion (RGB + V+) | `swin_t_mv_fusion` |

The conditions are summarized in [`../docs/EXPERIMENT_CONDITIONS.md`](../docs/EXPERIMENT_CONDITIONS.md); the full configs are `configs/experiments/<directory>.yaml`. Each directory holds:

- `metrics.json`: per-fold and aggregated PMAE/MAE for each test condition (`fixed`, `noisy`, `ingredient_removed`).
- `predictions.csv`: per-capture predictions for all five targets, with fold and condition.

Fixed-camera PMAE columns read `metrics.json` → `conditions.fixed.aggregate`. Broad-set PMAE is computed per fold over all 1,259 rows of `predictions.csv`, then reported as mean ± population std over the five folds. CV uses the `fixed` rows of `predictions.csv`. Supplementary Table 5 (fat, carbohydrate, protein) reads the same `metrics.json`.

## Table 5: supervised leftover-rate estimation (`leftover_estimation/`)

| Row | Directory and config |
|---|---|
| ResNet-50, same-plate reference | `resnet50_same_plate` |
| ResNet-50, 30% cross-plate reference | `resnet50_cross_plate30` |
| Swin-T, same-plate reference | `swin_t_same_plate` |
| Swin-T, 30% cross-plate reference | `swin_t_cross_plate30` |

Total and ingredient MAE come from `metrics.json` → `settings.fixed.aggregate`, multiplied by 100. Mass CV is computed from `predictions.csv` over the 75 image sets at the 75%, 50%, and 25% levels. Each set is a held-out dish and level with at least 3 plates whose GT leftover rates agree within 0.01. Every plate in a set shares the GT full-serving mass, so the CV of predicted remaining mass equals the CV of the predicted leftover rate.

## Figure 3: normalized food-mass predictions (`quantity_response/`)

| Panel | Data |
|---|---|
| (a) Qwen3.5-27B, RGB-image-only | `qwen27b/`, panel `a` of `points_mass.csv` |
| (b) Qwen3.5-27B with V+ | `qwen_volume_only/`, drawn by `analysis/plot_qwen_V_only.py` from `mllm_zero_shot/qwen27b/predictions.jsonl` |
| (c) ResNet-50 | `supervised/`, panel `a` of `points_mass.csv` (`resnet50_rgb`) |
| (d) ResNet V+ fusion | `supervised/`, panel `b` of `points_mass.csv` (`resnet50_mv_fusion`) |

The paper draws one panel per figure from these points with `analysis/plot_quantity_panels.py`; the output is byte-identical to the figures in the paper. The point files also hold data the paper does not show: energy points (`points_kcal.csv`), the +Menu+V+ panel and the four-condition average of `qwen27b/`.

## Supplementary material (`supplementary/`)

- `vp_scalar_stats/`: variability of the plate-wise scalar volume proxy within the 100 image sets (supplementary Tables 3 and 4).
- `lopo_swin/`: leave-one-plate-out evaluation of Swin-T RGB and Swin-T V+ fusion (supplementary Tables 6 and 7). `lopo_predictions.jsonl` holds the per-capture predictions; `leak_report.json` confirms that no capture of the held-out plate entered training or validation; `TABLES.md` is the aggregation written at run time by `analysis/aggregate_lopo.py`: its Table S1 is supplementary Table 6 and its Table S2 is supplementary Table 7 (the mass CV of the dish-level rows of Table 7 is computed by `scripts/verify_paper_tables.py`); Tables S3–S5 are additional diagnostics.

The scalar-volume CV summaries aggregate the per-image-set CVs after rounding them to three decimal
places in `vp_scalar_stats/1_set_cv.csv`, as implemented in `analysis/vp_scalar_stats.py`.
The reported median is 0.141; computing it before this rounding gives 0.142.

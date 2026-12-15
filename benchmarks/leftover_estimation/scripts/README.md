# leftover_estimation — scripts

Task-specific scripts for **leftover_estimation** (pre/post leftover-rate estimation
+ robustness). The arguments of the paper runs are in `configs/experiments/{resnet50,swin_t}_{same_plate,cross_plate30}.yaml`
(run with `scripts/run_experiment.py` or `scripts/reproduce_table5.sh`), not these defaults.

## Modules

| file | role |
|---|---|
| `pairs.py` | pre/post **pair construction** + recipe-level fold split. Derives leftover-rate labels from measured weight (`post / pre_100`, same plate), variable-K ingredient order (GT-backed), budget-fixed **cross-plate** swap (training-only), and the label guard (`_valid_label`). Importable like nutrition estimation `data.py`. |
| `data.py` | torch **pair Dataset** (`make_pair_dataset`): loads pre/post crops, independent aug per image (joint within image for rgb+2nd), padded ingredient targets + mask. modality `rgb` (main) / `rgbd` / `rgbv` (appendix). |
| `models.py` | **two-stream** regressor (`build_model`): `[f_pre, f_post, f_pre−f_post] → head` → (`total`, `ingredient[k_max]`), sigmoid to [0,1]. Weight-sharing, `use_pre=False` post-only baseline, optional depth/volume 2nd stream. Backbones: resnet18/50, convnext_tiny, swin_t. |
| `metrics.py` | `MAE_total`/`PMAE_total` (overall) + masked `MAE_ingredient`/`PMAE_ingredient`, reported **separately and per setting**; `aggregate_folds` → mean ± std. |
| `train.py` | recipe-level CV training. `L = L_total + α·L_ing` (masked L1). Saves best ckpt, loss-curve PNG, history, provenance (git hash, config/spec snapshot). |
| `eval.py` | per-fold ckpt eval on held-out recipes, **per setting** (the `fixed` setting of Table 5). Writes metrics.json, predictions.csv, pred-vs-GT PNGs. |
| `common.py` | provenance + JSON IO (no target standardization — rates are already [0,1]). |

## Main experiment (4 conditions)

backbone (CNN / Swin) × training pairs (`--cross-plate-ratio 0` / `>0`), test
always same-plate `fixed`. cross-plate is **budget-fixed** (total pairs constant,
a fraction of pres swapped to another plate; seed-fixed). Report fold mean ± std
with #pairs. Appendix (separate tables): noisy / ingredient_removed / post-only
(`--use-pre 0`) / full-training / volume-height diagnostics.

## Notes
- Global `k_max` (ingredient head dim) is derived from the recipe map over ALL
  recipes so it is fixed across folds.
- Labels: each rate is the post capture's food mass divided by the 100% food mass of the same plate;
  `_valid_label` drops pairs without a valid food mass.

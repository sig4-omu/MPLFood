# Metrics

Metrics are computed separately for each evaluation setting. See [the results guide](../results/README.md)
for the sample groups and aggregation used in each paper table.

## Nutrition estimation

The five targets are food mass (g), energy (kcal), fat (g), carbohydrate (g), and protein (g).
For target $t$, with ground truth $y_{i,t}$ and prediction $\hat y_{i,t}$:

```math
\mathrm{MAE}_t = \frac{1}{N}\sum_i|\hat y_{i,t}-y_{i,t}|,
\qquad
\mathrm{RMSE}_t = \sqrt{\frac{1}{N}\sum_i(\hat y_{i,t}-y_{i,t})^2}
```

```math
\mathrm{PMAE}_t = \frac{\mathrm{MAE}_t}{\frac{1}{N}\sum_i y_{i,t}},
\qquad
\mathrm{Mean\ PMAE} = \frac{1}{5}\sum_t\mathrm{PMAE}_t
```

MAE and RMSE use the target's units. PMAE is dimensionless and is multiplied by 100 when reported as
a percentage. Its denominator is the ground-truth mean of the same target on the same evaluation set.
Mean PMAE is the primary metric; MAE and RMSE provide errors in physical units.

All scored samples have five targets. Unresolved labels are excluded by the loader; empty-plate
training samples receive zero targets. A zero ground-truth mean produces `NaN` PMAE, which is
excluded from the mean across targets. Results are reported as the mean and population standard
deviation across the five dish-level folds. Per-target PMAE aggregation excludes `NaN` folds.

Implementation: [nutrition metrics](../benchmarks/nutrition_estimation/scripts/metrics.py).

## Leftover-rate estimation

Each input pair contains a full-serving reference and a remaining-food image. The targets are the
overall leftover rate $r_i$ and ingredient rates $r_{i,k}$, each in $[0,1]$.
The overall rate is remaining total mass divided by the full-serving mass on the same plate.
Ingredient rates use each ingredient's full-serving mass. These target ratios are clipped to $[0,1]$.

```math
\mathrm{MAE}_{\mathrm{total}} = \frac{1}{N}\sum_i|\hat r_i-r_i|,
\qquad
\mathrm{MAE}_{\mathrm{ingredient}} =
\frac{1}{N}\sum_i\frac{1}{K_i}\sum_{k=1}^{K_i}|\hat r_{i,k}-r_{i,k}|
```

Ingredient MAE first averages over the $K_i$ ingredients in a pair, then over pairs. Padding is
masked, and pairs with no valid ingredients are skipped. Invalid label pairs are excluded during
[pair construction](../benchmarks/leftover_estimation/scripts/pairs.py).

MAE is the primary metric. Multiplying a rate MAE by 100 gives percentage-point error.
Overall and ingredient scores are reported separately for fixed-camera, handheld, and
ingredient-removal evaluation.

Supplementary PMAE divides overall MAE by the mean overall ground-truth rate, or ingredient MAE by
the masked mean ground-truth ingredient rate. The latter mean weights each valid ingredient entry
equally. A zero denominator produces `NaN`; fold aggregation excludes these values.
Robustness degradation is the score for handheld or ingredient removal minus the fixed-camera score.

Implementation: [leftover-rate metrics](../benchmarks/leftover_estimation/scripts/metrics.py).

## Consistency across plates

For one dish, portion-size level, model, and prompt condition, let $\hat q_p$ be a mass or energy
prediction on plate $p$. The coefficient of variation uses the population standard deviation:

```math
\mathrm{CV}_q = \frac{\operatorname{std}_p(\hat q_p)}{\operatorname{mean}_p(\hat q_p)}
```

Mean CV averages the valid image-set CVs with equal weight. Fixed-camera plate-variation evaluation
uses 100 image sets (25 dishes × 4 levels × 6 plates). Leave-one-plate-out results use CV5 for the
five training plates and CV6 for all six plates; their PMAE is evaluated on the held-out plate.
The leftover-rate table uses the 75 image sets at levels 075/050/025 with at least three valid plates
and ground-truth rates agreeing within 0.01. See [the results guide](../results/README.md) for details.

For MLLMs, mass and energy CVs are computed separately within each
`(model_id, prior, condition, recipe_id, subset, leftover, ingredient_state)` group. Multiple captures
of a plate are averaged before computing CV across plates. A group requires at least two plates;
if either prediction mean has absolute value at most `1e-8`, the group is excluded from both mean CVs.
Accuracy is reported alongside CV using the same PMAE definition as above, over valid parsed
predictions in the selected evaluation setting. PMAE does not require a valid CV group.
Energy ground truth is derived from food masses and food-composition values.

Implementation: [MLLM metrics](../benchmarks/mllm_zero_shot/scripts/metrics.py) and
[paper-table verification](../scripts/verify_paper_tables.py).

## Quantity response

For dish $r$, plate $p$, portion-size level $l$, and target $t$ (mass or energy), the plotted ratios are:

```math
x_t(r,p,l) = \frac{y_t(r,p,l)}{y_t(r,p,100)},
\qquad
z_t(r,p,l) = \frac{\hat y_t(r,p,l)}{y_t(r,p,100)}
```

The horizontal coordinate is the measured ground-truth ratio, not the nominal portion-size level.
Both axes share the same full-serving denominator; energy ratios use derived energy labels.
Ratios above one are retained. A missing or non-positive denominator is an error.
The reference line $z=x$ represents an exact estimate.

Per-plate curves average the coordinates over dishes at each nominal level. Model or prompt
comparisons average over dishes and plates. Empty cells produce no point.

Confidence intervals use a recipe-level percentile bootstrap: sample dishes with replacement,
retain all their plate, level, and prompt rows, and recompute the pooled predicted-ratio mean.
The 2.5th and 97.5th percentiles give the 95% interval, shown at the observed mean horizontal
coordinate. Empty replicate cells are excluded. The released outputs use 5,000 replicates and
seed 0, as recorded in their provenance files; the MLLM plotting script defaults to 10,000 replicates.

Implementations: [MLLM quantity response](../benchmarks/mllm_zero_shot/scripts/plot_quantity_response.py)
and [supervised quantity response](../benchmarks/nutrition_estimation/scripts/plot_quantity_response_supervised.py).

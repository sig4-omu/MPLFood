# Volume proxy

The benchmark uses two geometry inputs derived from fixed-camera RGB-D captures:

| Input | Definition | Use |
|---|---|---|
| Volume map $M_V$ | Per-pixel food volume proxy in cm³ | RGB + $M_V$ nutrition-estimation models |
| Scalar volume $V$ | Mean of plate-wise volume sums for the same food state | MLLM volume prior |

These are geometry features estimated from depth and segmentation. They are not measured volume labels.

## Construction

1. Align food and empty-plate depth by the plate bounding box's center and scale.
2. Subtract food depth from the empty-plate reference and correct the plate-rim offset.
3. Clamp negative heights to zero and exclude invalid depth pixels.
4. Multiply height by pixel area and food probability to obtain $M_V$.

For pixel $x$, with depth and rim offset $o$ in millimeters and area $A$ in cm²:

```math
h(x) = \max(0, z_{\mathrm{empty}}(x) - z_{\mathrm{food}}(x) - o)
```

```math
M_V(x) = P_{\mathrm{food}}(x)\,\frac{h(x)}{10}\,A,
\qquad v_p = \sum_x M_V(x)
```

Invalid pixels contribute zero. The scalar prior averages the available positive fixed-camera
volumes within each `(recipe_id, subset, leftover, ingredient_state)` group:

```math
V = \frac{1}{|P|}\sum_{p\in P}v_p
```

Plate-variation groups contain six plates when all volumes are available. Each supervised input map
retains its own plate geometry. The loader applies `log1p(M_V / 0.01)` before model input resizing.

## Handheld and ingredient-removal captures

| Input | Handheld assignment | Matching fields |
|---|---|---|
| $M_V$ | Map of the corresponding fixed-camera capture | Dish, plate, portion-size level, and ingredient state |
| $V$ | Mean volume of the corresponding fixed-camera group | Dish, subset, portion-size level, and ingredient state |

Handheld evaluation uses fixed-camera geometry to assess robustness to changes in RGB appearance and
viewpoint. It does not evaluate volume recovery from handheld depth.
Ingredient-removal captures have their own fixed-camera maps and scalar groups.

See [volume implementation](volume_proxy_supplementary.md) for segmentation, alignment, and units.
The implementations are [build_volume.py](../benchmarks/nutrition_estimation/scripts/build_volume.py),
[the map loader](../benchmarks/nutrition_estimation/scripts/data.py), and
[build_volume_prior.py](../benchmarks/mllm_zero_shot/scripts/build_volume_prior.py).

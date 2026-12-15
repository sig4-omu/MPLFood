# Nutrition ground truth

| Path | Content |
|---|---|
| [`camera_ready/`](camera_ready/) | **Labels used by the paper.** Food mass, energy, fat, carbohydrate and protein per capture (`gt_by_sample.jsonl`), labels for all 1,585 annotated captures (`labels_by_capture.jsonl`), the food-code map and the seasoning model behind them, and checksums. |
| [`FOOD_CODES.md`](FOOD_CODES.md), `food_codes.csv` | Every food code used by `camera_ready/`, with its name in the composition table. Matches supplementary Table 2 of the camera-ready paper. |
| `nutrition_source.yaml` | Composition table file, its SHA-256, and the component keys used for each target. |
| [`recipes.md`](recipes.md), `recipes.csv` | `recipe_id` → dish name, recipe name, and source recipe URL. |
| `gt_build_method.md`, `ingredient_weight_method.md` | How ingredient masses were measured and assigned. |

How the labels are computed: each ingredient's measured mass times the nutrient values of its cooked
food code (Standard Tables of Food Composition in Japan 2020, Eighth Revised Edition), plus the
seasonings estimated from the recipe ratios for the residual mass of each dish (`camera_ready/seasoning_recipe_ratio_spec.json`).

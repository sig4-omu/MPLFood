# Dataset scope

MPLFood contains 1,693 RGB-D captures of 25 dishes. The released raw data uses this layout:

```text
MPLFood_raw/captures/
  plate_variation/{fixed_camera,handheld}/<recipe_id>/<sample_id>/
  {ingredient_only,ingredient_removal}/<recipe_id>/<sample_id>/
  empty_plate/plate_<x>/<sample_id>/
```

## Subsets

| Subset | Captures | Metadata values |
|---|---:|---|
| Fixed-camera plate variation | 600 | `subset=uniform_leftover`, `condition=fixed` |
| Handheld plate variation | 495 | `subset=uniform_leftover`, `condition=noisy` |
| Ingredient only | 326 | `subset=ingredient_only` |
| Ingredient removal | 164 | `subset=ingredient_removed` |
| Empty plate | 108 | `subset=empty_plate` |

Nutrition labels cover all 1,585 food captures. Empty-plate captures have no food labels and receive
zero targets when used for supervised training.

Every capture has a plate bounding box in `MPLFood_crops/bbox_gt.jsonl`: 1,565 come from the detector
(including nine low-confidence detections) and 128 from
[manual corrections](../preprocessing/plate_crop/bbox_corrections.jsonl).

## Capture selection

For repeated captures of a `sample_id`, the latest capture is retained. Lighting checks, four capture
errors, and manually filed duplicate captures are excluded. Unlabeled `skin_leftover` captures from
`recipe_11` and `recipe_16` are also excluded.

Seasonings were not weighed as individual ingredients. Their estimated contribution to dish labels
is defined in [the seasoning specification](../configs/nutrition/camera_ready/seasoning_recipe_ratio_spec.json).

Handheld captures reuse the matching fixed-camera labels and volume inputs. See
[data notes](DATA_NOTES.md) for label details and [volume proxy](volume_construction.md) for the reuse rules.

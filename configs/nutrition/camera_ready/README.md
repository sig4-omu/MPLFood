# Camera-ready labels

The labels used by every result of the paper.

| File | Content |
|---|---|
| `gt_by_sample.jsonl` | Food mass, energy, fat, carbohydrate and protein for the 1,090 fixed-camera food captures. Handheld captures use the label of the fixed-camera capture with the same dish, plate and portion-size level. |
| `labels_by_capture.jsonl` | Food-mass and energy labels for all 1,585 annotated captures (Table 3). |
| `recipe_foodcode_map.json` | Dish × ingredient → raw and cooked food code. The labels use the cooked code. Readable form: [`../FOOD_CODES.md`](../FOOD_CODES.md). |
| `seasoning_recipe_ratio_spec.json` | Seasoning composition per dish, used for the residual mass not weighed per ingredient. |
| `CHECKSUMS.sha256` | SHA-256 of the four files above (`sha256sum -c CHECKSUMS.sha256` in this directory). |

Notes on the labels: [`../../../docs/DATA_NOTES.md`](../../../docs/DATA_NOTES.md).

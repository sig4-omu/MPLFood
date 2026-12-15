# Data notes

## Labels

The released labels are in [configs/nutrition/camera_ready/](../configs/nutrition/camera_ready/).
Food mass is measured; energy and macronutrients are derived from ingredient masses, food-composition
values, and estimated seasonings. See [the food-code list](../configs/nutrition/FOOD_CODES.md).

For the 100 fixed-camera plate-variation image sets, the food-mass label is calculated as follows:

| Image sets | Food-mass label |
|---|---|
| 78 | Mean of all six plate-wise weighings |
| 19 | Mean of the 2–5 weighings retained after outlier removal |
| 3 (`recipe_03`, levels 025/050/075) | Full-serving mass minus cumulatively removed mass |

Energy labels differ slightly across plates in four sets, including `recipe_06` at level 025.
Handheld captures use the label of the fixed-camera capture with the same dish, plate, and portion-size
level: by reference in `gt_by_sample.jsonl` and by value in `labels_by_capture.jsonl`.
`white_sesame` (`recipe_19`) and `salmon_skin` (`recipe_11`) have no positive labeled mass, so their food
codes do not affect the targets.

## Depth

Fixed-camera depth is the per-pixel median of frames that pass a plate-position check in a 60-frame
burst. Of the 1,198 captures, 1,162 retain all 60 frames; the rest retain 45–59.

## Known issues

- The five handheld captures of `recipe_23`, plate P3, level 050, noise 1–5 duplicate the level-025
  images. Excluding them changes Table 3 broad-set PMAE by at most 0.2 percentage points.
- Food codes in raw `meta.json` files may differ from those used for the labels. For evaluation, use
  the dataset's `annotations/` or `configs/nutrition/camera_ready/`.

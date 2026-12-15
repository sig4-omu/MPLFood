# Image inputs

All three benchmark settings use 384 × 384 plate crops, resized to each model's input resolution.
The [plate detector](../models/yolo_plate/README.md) and manual corrections define the plate bounding
boxes. See [plate preprocessing](../preprocessing/plate_crop/README.md) for crop generation.

Cropping gives food on small plates and at small portion sizes sufficient image area for comparison
across plates. Evaluation therefore uses a consistent plate-centered input.

## Physical scale

Crop resizing normalizes image size. Physical height and volume are calculated from depth,
plate dimensions, and an empty-plate reference. See [volume proxy](volume_construction.md).

Model input sizes are listed in [experiment conditions](EXPERIMENT_CONDITIONS.md) and
[the experiment configs](../configs/experiments/).

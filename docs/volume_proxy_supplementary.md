# Volume implementation

This document specifies the calculation summarized in [volume proxy](volume_construction.md).
The implementation is [build_volume.py](../benchmarks/nutrition_estimation/scripts/build_volume.py).

## Food segmentation

| Setting | Value |
|---|---|
| Model | U-Net with an ImageNet-pretrained MobileNetV3-small encoder; one output channel |
| Training data | UEC-FoodPix and FoodSeg103, combined as binary food/background masks (`mask > 127`) |
| Loss | Equal-weight BCE and Dice |
| Optimization | AdamW, learning rate 1e-3, weight decay 1e-4; cosine schedule with 5 warmup epochs |
| Training | Up to 100 epochs, batch size 16; early stopping on validation IoU |
| Input | RGB resized to 448 × 448; ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` |
| Output | Sigmoid food probability, resized to the original 640 × 480 image |

[food_seg.py](../benchmarks/nutrition_estimation/scripts/food_seg.py) also accepts a two-channel output,
using the softmax probability of the food channel. Volume integration uses soft probabilities;
the binary threshold in [the model config](../models/food_seg/config.json) is not applied.

## Empty-plate reference

`build_templates` groups empty-plate depth captures by plate type. Each capture is resampled into a
256 × 256 frame with a plate diameter of 200 pixels. The reference is the per-pixel median of valid
depth values. Dishes without an empty-plate capture use the reference for the same plate type.

Food and reference depth are aligned by bounding-box center and scale, without rotation. The crop
metadata provides `plate_bbox_xyxy`, `crop_box_xyxy`, and `plate_dims_mm`.

## Height and valid pixels

Depth is in millimeters; zero denotes invalid depth. Bilinear depth sampling divides the sampled
depth by the sampled validity weight when that weight exceeds 0.3. A pixel contributes only when
both food depth and reference depth are valid.

The rim offset $o$ is the median empty-minus-food depth on the annulus with normalized radius
`0.85 < r < 1.0`. It is zero when the annulus has at most 20 valid pixels.

```math
h(x) = \max(0, z_{\mathrm{empty}}(x) - z_{\mathrm{food}}(x) - o)
```

Invalid pixels are set to zero after offset correction.

## Pixel area and volume

For a plate bounding box of width $b_w$ and height $b_h$, physical plate dimensions $p_w,p_h$ in
millimeters, and crop bounds $(x_1,y_1,x_2,y_2)$, the pixel scale is:

```math
s = \frac{1}{2}\left(
\frac{p_w}{b_w}\frac{x_2-x_1}{384}
+ \frac{p_h}{b_h}\frac{y_2-y_1}{384}
\right),
\qquad A = \frac{s^2}{100}
```

The implementation uses a constant area $A$ in cm² within each image. The output is a 384 × 384 map:

```math
M_V(x) = P_{\mathrm{food}}(x)\,\frac{h(x)}{10}\,A,
\qquad v_p = \sum_x M_V(x)
```

Each map stores cm³ per pixel; its sum `V_cm3` is the plate-wise scalar volume in cm³.
The volume index also records rim offset, valid-pixel count, soft food area, and pixel scale.

## Model inputs

[The supervised loader](../benchmarks/nutrition_estimation/scripts/data.py) reads per-capture maps,
reuses the matching fixed-camera map for handheld captures, and applies `log1p(M_V / 0.01)`.

[The scalar converter](../benchmarks/mllm_zero_shot/scripts/build_volume_prior.py) groups positive
fixed-camera `V_cm3` values by `(recipe_id, subset, leftover, ingredient_state)` and averages them
across plates. The scalar prior uses geometry-derived volume; mass and implied-density columns in
the source index are not included in the prompt. See [volume proxy](volume_construction.md) for the
matching rules.

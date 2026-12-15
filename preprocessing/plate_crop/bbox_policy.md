# Plate bounding-box policy

> The plate bbox annotates the **PLATE outer edge only**. Food that
> overflows the plate is **NOT** included in the bbox. Overflow and surrounding
> context are handled later by a **crop margin** applied to the plate bbox.
>
> So: `bbox = plate only` (consistent), and `crop = plate bbox + margin`.
>
> This holds for **both** YOLO auto boxes and human manual corrections — they must
> use the same definition so auto and manual stay consistent.

## Why (the bbox has two uses with opposite needs)

| use | needs |
|---|---|
| model-input crop (all three settings) | the food to be visible (including overflow) |
| volume `V` / metric scale (`docs/volume_construction.md`) | the **true plate boundary** (known plate size → pixels↔mm) |

A food-inclusive bbox would vary with the food, destroy the plate boundary that
metric scale / volume depend on, and make auto (plate) and manual (food) boxes
inconsistent. Overflowing food is also outside the plate depth region, so it is
not part of the plate-based volume anyway; the measured-weight GT already
accounts for it, and the crop **margin** lets the model still see it.

## How to annotate (this applies in the review tool)

- **Draw the plate's outer edge.** Deep bowl → the bowl's outer rim. Flat plate →
  the plate's outer rim.
- **Ignore food hanging over the edge** — do not stretch the box to cover it.
- Minor overflow is fine; it is absorbed by the crop margin.
- Mark **no_plate** only when there is genuinely no plate to bound.
- Extreme overflow (rare) is an edge case — keep the plate box; if the margin
  later proves too small, raise the margin globally rather than per-image.

## Cropping

Pipeline (RGB and depth use the exact same box/steps so they stay aligned):

```
1. plate bbox (bbox_gt)
2. + margin 5%            expand each side by 5% of the bbox size
3. square (method A)      expand the SHORTER side to the longer one, centered
                          (adds a little real surrounding pixels; no distortion)
4. crop                   pad (reflect) where the square exceeds the image (noisy: plate fills frame)
5. resize -> 384x384      canonical crop, same for RGB and depth
```

- **margin = 5%** (overflow is minimal; tight crop keeps focus on the plate, which
  is what the benchmark wants — performance should not track plate apparent size).
- **square = method A** (expand short side), not aspect-distorting resize.
- **canonical size = 384x384.** Covers the comparison models (≤299) with headroom
  and matches the ~200–400px native plate crop, avoiding the over-upscaling that
  448 would cause; also future-proof for 384-input ViT/Swin.

Per-model input (resize from the 384 canonical at train time):

| model | input |
|---|---|
| ResNet-50 / ConvNeXt / Swin | 384 → 224 |
| Inception v3 | 384 → 299 |
| 384-input ViT/Swin | 384 (as-is) |

- **Metric scale (area / height / volume) is NOT taken from the 384 image.** It
  comes from the **original-image plate bbox + RealSense depth + known plate
  dimensions** (Table 1 of the paper / `../../docs/volume_construction.md`).
  The 384 crop is only the visual model input.

### Why 384×384

Most models take 224×224 input (InceptionV3: 299×299). The plate regions of the original images are about
200–400 px, so 448×448 would upsample most samples; 384×384 covers the 224/299-input models. Physical scale
comes from the plate bbox in the original image and the known plate dimensions, not from the crop.

## Consequence for the artifacts

- `bbox_gt` (auto ∪ human corrections) = **plate boxes**.
- The crop step adds the margin; it does not change the stored plate bbox.

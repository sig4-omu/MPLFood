# Food segmentation model (binary food / background)

Produces the food-probability map used as a soft weight when constructing the volume-proxy
maps for **$M_V$-fusion models** and MLLM volume cues.
The paper's experiments use the precomputed maps in `MPLFood_crops.zip` and do not require
these weights. Rebuilding the maps requires the segmentation weights. See
[volume construction](../../docs/volume_construction.md).

## Files

| file | tracked? | note |
|---|---|---|
| `food_seg.onnx` | **no** (gitignored, `models/**/*.onnx`) | ONNX weights, 14 MB |
| `config.json` | yes | preprocessing + postprocess spec |
| `labels.txt` | yes | `0 background`, `1 food` |

The `.onnx` file is not included in this repository.

## Provenance

- A U-Net with a MobileNetV3-small encoder, trained on UEC-FoodPix Complete and FoodSeg103 as a binary
  food/background segmenter (see `docs/volume_proxy_supplementary.md`). The weights are not included; the
  volume-proxy maps built with it are part of `MPLFood_crops.zip`.

## Inference spec (`config.json`)

- input: `448×448`, RGB, ImageNet `mean=[0.485,0.456,0.406] std=[0.229,0.224,0.225]`
- output: `logits` → `binary_sigmoid_mask`, threshold `0.5`
- For the $M_V$-fusion models we use the **sigmoid probability** (soft mask), not the
  thresholded mask, as the per-pixel food weight.

## Usage

Run on the **original `color.png`** (pre-crop, 640×480), not the 384² plate-crop
crop — the volume/height is computed in original coordinates and only the final
V map is projected into the crop frame (see `volume_construction.md` and the
nutrition estimation volume-prep script). `onnxruntime` (CPU) is in
`requirements.txt`.

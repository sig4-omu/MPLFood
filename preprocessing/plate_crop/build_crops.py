#!/usr/bin/env python3
"""plate-crop canonical crops: bbox_gt -> 384x384 RGB + depth per adopted capture.

Pipeline (see bbox_policy.md): plate bbox -> +5% margin -> square (expand short
side, centred) -> crop (reflect pad for RGB, 0 pad for depth where it exceeds the
image) -> resize 384x384 (RGB bilinear, depth nearest). Metric scale is NOT taken
from the 384 image; the plate bbox (original coords) + plate dims are stored in
meta so area/height/volume come from the original image + known plate size.

Output (3 levels: root / recipe / sample):
  /data/crops/<recipe_id>/<sample_id>/{rgb.png, depth.npy, meta.json}
  /data/crops/manifest.jsonl

Run in the container:
  python preprocessing/plate_crop/build_crops.py
"""
import json, os, glob
import numpy as np
import cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(HERE, "_out/yolo_bbox/bbox_gt.jsonl")
DATA = os.environ.get("MPLFOOD_RAW", "/data/datasets")
OUT = "/data/crops"
MARGIN = 0.05
SIZE = 384
# plate specs (Table 1 of the paper: mm + empty weight); used for metric scale, not pixels.
PLATES = {
    "a": dict(w=125, h=125, depth=61, empty_g=50.9, type="small_bowl"),
    "b": dict(w=172, h=167, depth=47, empty_g=72.5, type="medium_bowl"),
    "c": dict(w=208, h=203, depth=50, empty_g=99.9, type="large_bowl"),
    "d": dict(w=267, h=260, depth=32, empty_g=144.9, type="large_flat_plate"),
    "f": dict(w=150, h=150, depth=23, empty_g=200.5, type="medium_flat_plate"),
    "g": dict(w=200, h=200, depth=18, empty_g=244.0, type="medium_large_flat_plate"),
}

def square_margin_box(b, W, H):
    x0, y0, x1, y1 = b
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    w, h = (x1 - x0) * (1 + 2 * MARGIN), (y1 - y0) * (1 + 2 * MARGIN)
    s = max(w, h)
    return [int(round(cx - s / 2)), int(round(cy - s / 2)),
            int(round(cx + s / 2)), int(round(cy + s / 2))]

def crop_pad(arr, box, pad_mode, pad_val=0):
    """crop box (may exceed bounds) with padding; arr HxW or HxWxC."""
    x0, y0, x1, y1 = box
    H, W = arr.shape[:2]
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x1 - W), max(0, y1 - H)
    if pl or pt or pr or pb:
        pad = [(pt, pb), (pl, pr)] + ([(0, 0)] if arr.ndim == 3 else [])
        arr = np.pad(arr, pad, mode=pad_mode) if pad_mode == "reflect" \
            else np.pad(arr, pad, mode="constant", constant_values=pad_val)
        x0, y0, x1, y1 = x0 + pl, y0 + pt, x1 + pl, y1 + pt
    return arr[y0:y1, x0:x1]

rows = [json.loads(l) for l in open(GT)]
man = open(os.path.join(OUT, "manifest.jsonl"), "w")
n = 0
for r in rows:
    cid = r["capture_id"]
    # group dir = recipe_id; empties without a recipe number fall back to the subset.
    rid = r.get("recipe_id") or r.get("subset") or "_misc"
    sid = r["sample_id"]
    box0 = r.get("bbox_xyxy")
    rgb_path = os.path.join(DATA, r["path"])
    dep_path = os.path.join(os.path.dirname(rgb_path), "depth_aligned.npy")
    if box0 is None or not os.path.isfile(rgb_path):
        continue
    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    H, W = rgb.shape[:2]
    box = square_margin_box(box0, W, H)
    rgb_c = crop_pad(rgb, box, "reflect")
    rgb_c = cv2.resize(rgb_c, (SIZE, SIZE),
                       interpolation=cv2.INTER_AREA if rgb_c.shape[0] > SIZE else cv2.INTER_LINEAR)
    dep_c = None
    if os.path.isfile(dep_path):
        dep = np.load(dep_path)
        dep_c = crop_pad(dep, box, "constant", 0)
        dep_c = cv2.resize(dep_c, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)

    d = os.path.join(OUT, rid, sid)
    os.makedirs(d, exist_ok=True)
    Image.fromarray(rgb_c).save(os.path.join(d, "rgb.png"))
    if dep_c is not None:
        np.save(os.path.join(d, "depth.npy"), dep_c.astype(np.uint16))
    plate = PLATES.get(r.get("plate_id"))
    meta = dict(
        capture_id=cid, sample_id=sid, recipe_id=rid, plate_id=r.get("plate_id"),
        leftover=r.get("leftover"), condition=r.get("condition"), subset=r.get("subset"),
        source_image=r["path"], crop_size=[SIZE, SIZE], margin=MARGIN, square_method="A",
        plate_bbox_xyxy=box0, crop_box_xyxy=box, orig_wh=[W, H], bbox_source=r.get("bbox_source"),
        plate_dims_mm=plate, gt_sample_id=r.get("gt_sample_id", sid),
        has_depth=dep_c is not None,
        note="metric area/height/volume come from plate_bbox + plate_dims + original depth, not the 384 crop",
    )
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), ensure_ascii=False, indent=2)
    man.write(json.dumps(dict(sample_id=sid, recipe_id=rid, plate_id=r.get("plate_id"),
                              leftover=r.get("leftover"), condition=r.get("condition"), subset=r.get("subset"),
                              rgb=f"{rid}/{sid}/rgb.png", depth=f"{rid}/{sid}/depth.npy",
                              meta=f"{rid}/{sid}/meta.json", gt_sample_id=r.get("gt_sample_id", sid),
                              bbox_source=r.get("bbox_source")), ensure_ascii=False) + "\n")
    n += 1
    if n % 300 == 0:
        print(f"  {n}/{len(rows)}")
man.close()
print(f"wrote {n} crops -> {OUT}/<recipe>/<sample>/{{rgb.png,depth.npy,meta.json}} + manifest.jsonl")

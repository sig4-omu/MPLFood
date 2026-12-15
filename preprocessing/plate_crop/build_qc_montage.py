#!/usr/bin/env python3
"""QC montage: overlay each adopted bbox on its color.png, 50 thumbnails per sheet.
Source-color-coded; uncertain ones (human / low-conf / multi) come first so you can
re-check the risky boxes on the early sheets.

  python preprocessing/plate_crop/build_qc_montage.py
"""
import json, os
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(HERE, "_out/yolo_bbox/bbox_gt.jsonl")
ROOT = os.environ.get("MPLFOOD_RAW", "/data/datasets")
OUT = os.path.join(HERE, "_out/qc_montage")
os.makedirs(OUT, exist_ok=True)

COLS, ROWS = 10, 5                  # 50 per sheet
TW, TH, LH = 240, 180, 22           # thumb w/h + label strip
COLOR = {"human": (240, 60, 60), "yolo_lowconf": (250, 160, 40),
         "yolo_multi": (60, 120, 240), "yolo": (60, 200, 90), None: (150, 150, 150)}
RANK = {"human": 0, "yolo_lowconf": 1, "yolo_multi": 2, "yolo": 3}

rows = [json.loads(l) for l in open(GT)]
# uncertain first, then by capture_id
rows.sort(key=lambda r: (RANK.get(r.get("bbox_source"), 9), r["capture_id"]))
font = ImageFont.load_default()
per = COLS * ROWS
n_sheets = (len(rows) + per - 1) // per
print(f"bbox_gt: {len(rows)}  ->  {n_sheets} sheets ({per}/sheet)")

def short(r):
    s = r["sample_id"]
    return (s[:30]) + (f"  {r.get('bbox_source','?')}")

for s in range(n_sheets):
    chunk = rows[s * per:(s + 1) * per]
    W = COLS * TW
    H = ROWS * (TH + LH)
    sheet = Image.new("RGB", (W, H), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(chunk):
        cx, cy = (i % COLS) * TW, (i // COLS) * (TH + LH)
        try:
            im = Image.open(os.path.join(ROOT, r["path"])).convert("RGB")
        except Exception:
            continue
        ow, oh = im.size
        th = im.resize((TW, TH))
        sheet.paste(th, (cx, cy))
        col = COLOR.get(r.get("bbox_source"))
        b = r.get("bbox_xyxy")
        if b:
            sx, sy = TW / ow, TH / oh
            # bbox in a fixed high-contrast color (visible on any food); source is the label strip.
            d.rectangle([cx + b[0] * sx, cy + b[1] * sy, cx + b[2] * sx, cy + b[3] * sy],
                        outline=(60, 255, 60), width=3)
        d.rectangle([cx, cy + TH, cx + TW, cy + TH + LH], fill=col)
        d.text((cx + 3, cy + TH + 5), short(r), fill=(10, 10, 10), font=font)
    out = os.path.join(OUT, f"montage_{s+1:03d}.png")
    sheet.save(out)
print(f"wrote {n_sheets} sheets -> {OUT}/montage_001.png ...")
print("order: human (red) -> low-conf (orange) -> multi (blue) -> auto (green)")

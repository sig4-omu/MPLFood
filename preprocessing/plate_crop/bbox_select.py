#!/usr/bin/env python3
"""plate-crop plate-bbox selection — the STANDARD criteria (reusable for new data).

Selection rules (applied identically to current and future captures):
  - n == 1 (conf >= CONF_MAIN)        -> adopt            (status=auto,         source=yolo)
  - n >= 2                            -> adopt highest-conf box
                                                          (status=auto,         source=yolo_multi)
  - n == 0 at CONF_MAIN               -> retry at CONF_LOW, adopt best if any
                                                          (status=auto_lowconf, source=yolo_lowconf)
  - selected box touches image border -> hand-fix         (status=manual_border, source=yolo*)
  - still nothing at CONF_LOW         -> draw by hand      (status=manual_nobox,  source=none)

Auto results are regenerable (written under the gitignored _out/). Human fixes go
into the tracked bbox_corrections.jsonl and override the auto box; the final
bbox_gt is auto(adopted) UNION corrections (see bbox_merge step / README).

Reads the raw captures of MPLFood_raw (mounted at /data/datasets; set MPLFOOD_RAW otherwise),
captures/<subset directory>/.../<sample_id>/color.png; nothing is written into the dataset.
Run in the container:
  python preprocessing/plate_crop/bbox_select.py [glob_under_captures]
"""
import glob, hashlib, json, os, re, sys, datetime
from collections import Counter
from ultralytics import YOLO
from PIL import Image, ImageDraw
import torch, ultralytics

DATA = os.environ.get("MPLFOOD_RAW", "/data/datasets")
# subset directory of MPLFood_raw (paper names) -> `subset` field of the annotations
SUBSET_OF_DIR = {"plate_variation": "uniform_leftover", "ingredient_only": "ingredient_only",
                 "ingredient_removal": "ingredient_removed", "empty_plate": "empty_plate"}
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHT = os.path.join(HERE, "..", "..", "models/yolo_plate/yolo_plate.pt")
OUT = os.path.join(HERE, "_out/yolo_bbox")
CONF_MAIN = 0.25         # primary detection threshold
CONF_LOW = 0.05          # retry threshold for zero-detection captures (adopt low conf)
BORDER_PX = 2            # bbox within this many px of an edge -> border_touch

# optional arg: a glob relative to DATA/captures, e.g. "plate_variation/fixed_camera/recipe_02/**/color.png"
sub = sys.argv[1] if len(sys.argv) > 1 else "**/color.png"

os.makedirs(f"{OUT}/manual_overlays", exist_ok=True)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def parse(path):
    parts = path.split("/")
    sample_id = parts[-2]
    subset = SUBSET_OF_DIR[os.path.relpath(path, f"{DATA}/captures").split("/")[0]]
    with open(os.path.join(os.path.dirname(path), "meta.json"), encoding="utf-8") as fh:
        timestamp = json.load(fh)["timestamp"]
    rec = re.search(r"recipe_\d+", sample_id)
    plate = re.search(r"plate_([a-z])", sample_id)
    noise = re.search(r"noise_(\d+)", sample_id)
    cond = "noisy" if ("noisy" in sample_id or noise) else ("fixed" if "fixed" in sample_id else None)
    lo = re.search(r"_(\d{3})(?:_|$)", sample_id)
    return dict(sample_id=sample_id, timestamp=timestamp, subset=subset,
                recipe_id=rec.group(0) if rec else None,
                plate_id=plate.group(1) if plate else None,
                condition=cond, noise_k=int(noise.group(1)) if noise else None,
                leftover=lo.group(1) if lo else None)

def best_box(res):
    b = res.boxes
    if len(b) == 0:
        return None, 0.0, len(b)
    confs = [float(c) for c in b.conf]
    j = max(range(len(b)), key=lambda k: confs[k])
    return [int(v) for v in b.xyxy[j].tolist()], confs[j], len(b)

def is_border(xyxy, w, h):
    return xyxy[0] <= BORDER_PX or xyxy[1] <= BORDER_PX or xyxy[2] >= w - BORDER_PX or xyxy[3] >= h - BORDER_PX

dev = 0 if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} cuda={torch.cuda.is_available()} ultralytics {ultralytics.__version__} device={dev}")
model = YOLO(WEIGHT)
# MPLFood_raw holds exactly the captures of the dataset (docs/dataset_scope.md).
paths = sorted(glob.glob(f"{DATA}/captures/{sub}", recursive=True))
print(f"captures: {len(paths)}  (filter: {sub})")

records, manual = [], []
for i, p in enumerate(paths, 1):
    res = model(p, device=dev, conf=CONF_MAIN, verbose=False)[0]
    h, w = res.orig_shape
    xyxy, conf, n = best_box(res)
    if n == 0:
        res2 = model(p, device=dev, conf=CONF_LOW, verbose=False)[0]
        xyxy, conf, n2 = best_box(res2)
        if n2 == 0:
            status, source = "manual_nobox", "none"
        else:
            source = "yolo_lowconf"
            status = "manual_border" if is_border(xyxy, w, h) else "auto_lowconf"
    else:
        source = "yolo_multi" if n > 1 else "yolo"
        status = "manual_border" if is_border(xyxy, w, h) else "auto"
    m = parse(p)
    rec = dict(capture_id=f"{m['sample_id']}/{m['timestamp']}",
               path=os.path.relpath(p, DATA), **m,
               n_boxes=n, conf=round(conf, 4), bbox_xyxy=xyxy,
               img_wh=[w, h], status=status, source=source)
    records.append(rec)
    if status.startswith("manual"):
        manual.append(rec)
    if i % 200 == 0:
        print(f"  {i}/{len(paths)}")

# provenance
meta = dict(generated_at=datetime.datetime.utcnow().isoformat() + "Z",
            weight="models/yolo_plate/yolo_plate.pt", weight_sha256=sha256(WEIGHT),
            conf_main=CONF_MAIN, conf_low=CONF_LOW, border_px=BORDER_PX,
            torch=torch.__version__, ultralytics=ultralytics.__version__,
            n_captures=len(records), filter=sub)
with open(f"{OUT}/meta.json", "w") as f:
    json.dump(meta, f, indent=2)
with open(f"{OUT}/bbox_auto.jsonl", "w") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(f"{OUT}/manual_queue.jsonl", "w") as f:
    for r in manual:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

status_c = Counter(r["status"] for r in records)
source_c = Counter(r["source"] for r in records)
man_by_kind = Counter(r["status"] for r in manual)
man_by_plate = Counter(r["plate_id"] for r in manual)
with open(f"{OUT}/summary.md", "w") as f:
    f.write("# plate-crop bbox selection summary\n\n")
    f.write(f"- captures: **{len(records)}**\n- status: {dict(status_c)}\n- source: {dict(source_c)}\n\n")
    f.write(f"## manual queue ({len(manual)})\n\n- by kind: {dict(man_by_kind)}\n- by plate: {dict(sorted(man_by_plate.items(), key=lambda x:str(x[0])))}\n\n")
    for r in sorted(manual, key=lambda r: (r["status"], -r["conf"])):
        f.write(f"- {r['status']} conf={r['conf']:.3f} `{r['capture_id']}`\n")

# overlays for the manual queue (what the human will hand-fix)
for r in manual:
    p = os.path.join(DATA, r["path"])
    im = Image.open(p).convert("RGB"); d = ImageDraw.Draw(im)
    if r["bbox_xyxy"]:
        d.rectangle(r["bbox_xyxy"], outline=(255, 0, 0), width=3)
    d.text((5, 5), f"{r['status']} {r['conf']:.2f}", fill=(255, 255, 0))
    im.save(f"{OUT}/manual_overlays/{r['status']}_{r['conf']:.2f}_{r['capture_id'].replace('/','__')}.png")

print(f"\nwrote bbox_auto.jsonl ({len(records)}), manual_queue.jsonl ({len(manual)}), meta.json, summary.md")
print(f"status: {dict(status_c)}")
print(f"manual by kind: {dict(man_by_kind)}")

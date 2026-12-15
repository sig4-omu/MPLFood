#!/usr/bin/env python3
"""Merge auto bboxes with human corrections into the final bbox_gt.

  bbox_gt = bbox_auto (status auto / auto_lowconf)
            OVERRIDDEN by bbox_corrections.jsonl (human review of the manual queue)

Each row gets a `bbox_source`: yolo / yolo_multi / yolo_lowconf (auto) or
human (accepted / corrected / no_plate). Captures still without a usable box
(human marked no_plate, or auto manual-status never reviewed) are reported.

  python preprocessing/plate_crop/bbox_merge.py
"""
import json, os, collections

HERE = os.path.dirname(os.path.abspath(__file__))
AUTO = os.path.join(HERE, "_out/yolo_bbox/bbox_auto.jsonl")
CORR = os.path.join(HERE, "bbox_corrections.jsonl")
OUT = os.path.join(HERE, "_out/yolo_bbox/bbox_gt.jsonl")

def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

corr = {}
for r in load(CORR):                       # last correction per capture wins
    corr[r["capture_id"]] = r

rows, gaps = [], []
for a in load(AUTO):
    cid = a["capture_id"]
    c = corr.get(cid)
    if c is not None:
        bbox = c.get("bbox_xyxy")
        rec = {**a, "bbox_xyxy": bbox,
               "bbox_source": "human", "review_action": c.get("action"),
               "status": "manual_no_plate" if c.get("action") == "no_plate" else "human"}
    else:
        rec = {**a, "bbox_source": a.get("source")}
        if a["status"].startswith("manual"):
            rec["status"] = "manual_unreviewed"
    rows.append(rec)
    if rec.get("bbox_xyxy") is None:
        gaps.append((cid, rec["status"]))

with open(OUT, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

by_status = collections.Counter(r["status"] for r in rows)
by_source = collections.Counter(r["bbox_source"] for r in rows)
print(f"bbox_gt: {len(rows)}  with box: {len(rows)-len(gaps)}  no box: {len(gaps)}")
print(f"status: {dict(by_status)}")
print(f"source: {dict(by_source)}")
if gaps:
    print(f"no-box (review needed / no_plate): {gaps[:20]}")
print(f"wrote {OUT}")

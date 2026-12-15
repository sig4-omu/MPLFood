"""Crop-pre (original-coordinate) food volume construction for the $M_V$-fusion models.

Per the agreed design (docs/volume_construction.md + thread):

1. Define a per-capture PLATE-NORMALIZED frame: center on the plate bbox and fix
   the plate pixel-diameter (center + scale alignment). Plate geometry comes from
   the plate-crop meta (`plate_bbox_xyxy`, `plate_dims_mm`) in ORIGINAL coords.
2. Build a per-plate-TYPE canonical empty template by averaging the empty
   captures' depths in that normalized frame (denoised z_empty; covers the 8
   recipes that have no empty capture of their own).
3. For each food capture, sample the ORIGINAL depth (not the doubly-resampled
   plate-crop depth) and the seg food-probability, look up the empty template at
   the same plate-relative position, remove a rim Z-offset, and integrate
   `V = p_food * max(0, z_empty - z_food) * dA`.
4. Emit the per-pixel local volume map in the plate-crop CROP frame (384x384), aligned
   with the RGB crop, plus a scalar V and `implied_density = mass_gt / V` for QC.

Volume is built from FIXED captures only; noisy reuse of fixed V is handled at
load time, not here (volume_construction.md).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from food_seg import FoodSegmenter  # noqa: E402

DS = Path(os.environ.get("MPLFOOD_RAW", "/data/datasets"))
CROPS = Path("/data/crops")
N_CANON = 256          # canonical frame size (px)
D_CANON = 200.0        # plate target diameter in canonical px (~78% of frame)
CROP_PX = 384          # plate-crop size


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def orig_paths(meta: dict) -> tuple[Path, Path]:
    color = DS / meta["source_image"]
    return color, color.parent / "depth_aligned.npy"


def load_depth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path).astype(np.float32)  # (H,W) mm, 0 = invalid
    return d, (d > 0).astype(np.float32)


def plate_geom(meta: dict):
    x1, y1, x2, y2 = meta["plate_bbox_xyxy"]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bw, bh = (x2 - x1), (y2 - y1)
    pd = meta["plate_dims_mm"]
    return cx, cy, bw, bh, float(pd["w"]), float(pd["h"]), pd.get("type", "?")


def _sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear sample img at (xs,ys) float pixel coords (0 outside bounds)."""
    h, w = img.shape
    x0 = np.floor(xs).astype(np.int64); y0 = np.floor(ys).astype(np.int64)
    x1 = x0 + 1; y1 = y0 + 1
    wx = (xs - x0).astype(np.float32); wy = (ys - y0).astype(np.float32)

    def gv(yy, xx):
        m = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        out = np.zeros(xs.shape, dtype=np.float32)
        out[m] = img[yy[m], xx[m]]
        return out

    Ia = gv(y0, x0); Ib = gv(y0, x1); Ic = gv(y1, x0); Id = gv(y1, x1)
    return (Ia * (1 - wx) * (1 - wy) + Ib * wx * (1 - wy)
            + Ic * (1 - wx) * wy + Id * wx * wy)


def _sample_valid(depth, valid, xs, ys):
    """Bilinear depth ignoring invalid (0) pixels; returns (depth, validity)."""
    d = _sample(depth, xs, ys)
    v = _sample(valid, xs, ys)
    out = np.where(v > 0.3, d / np.maximum(v, 1e-6), 0.0)
    return out, (v > 0.3)


# --------------------------------------------------------------------------- #
# Canonical empty templates (per plate type)
# --------------------------------------------------------------------------- #
def to_canonical(depth, valid, cx, cy, bw, bh):
    """Resample an original-coord depth into the NxN plate-normalized frame."""
    jj, ii = np.meshgrid(np.arange(N_CANON), np.arange(N_CANON))
    sx = bw / D_CANON  # original px per canonical px
    sy = bh / D_CANON
    ox = cx + (jj - N_CANON / 2.0) * sx
    oy = cy + (ii - N_CANON / 2.0) * sy
    d, v = _sample_valid(depth, valid, ox.ravel(), oy.ravel())
    return d.reshape(N_CANON, N_CANON), v.reshape(N_CANON, N_CANON)


def build_templates(verbose=True) -> dict[str, np.ndarray]:
    """Per-plate-type canonical empty template (robust mean over empties)."""
    by_type: dict[str, list] = {}
    for mp in CROPS.glob("*/*/meta.json"):
        m = json.loads(mp.read_text())
        if m.get("subset") != "empty_plate":
            continue
        _, dpath = orig_paths(m)
        if not dpath.exists():
            continue
        cx, cy, bw, bh, _, _, ptype = plate_geom(m)
        depth, valid = load_depth(dpath)
        dc, vc = to_canonical(depth, valid, cx, cy, bw, bh)
        by_type.setdefault(ptype, []).append(np.where(vc > 0, dc, np.nan))
    templates = {}
    for ptype, stack in by_type.items():
        arr = np.stack(stack)
        templ = np.nanmedian(arr, axis=0)  # robust to per-capture noise
        templ = np.nan_to_num(templ, nan=0.0)
        templates[ptype] = templ.astype(np.float32)
        if verbose:
            print(f"[template] {ptype:24s} from {len(stack):3d} empties  "
                  f"depth med={np.median(templ[templ>0]):.0f}mm")
    return templates


# --------------------------------------------------------------------------- #
# Per-sample volume in the crop frame
# --------------------------------------------------------------------------- #
def compute_volume(meta, template, seg_prob, depth, valid):
    cx, cy, bw, bh, pw, ph, ptype = plate_geom(meta)
    x1, y1, x2, y2 = meta["crop_box_xyxy"]

    # crop-frame pixel grid -> original coords
    jj, ii = np.meshgrid(np.arange(CROP_PX), np.arange(CROP_PX))
    ox = x1 + (jj + 0.5) / CROP_PX * (x2 - x1)
    oy = y1 + (ii + 0.5) / CROP_PX * (y2 - y1)

    # food depth + mask at those original positions
    fd, fv = _sample_valid(depth, valid, ox.ravel(), oy.ravel())
    fd = fd.reshape(CROP_PX, CROP_PX); fv = fv.reshape(CROP_PX, CROP_PX)
    pm = _sample(seg_prob, ox.ravel(), oy.ravel()).reshape(CROP_PX, CROP_PX)

    # empty template at the SAME plate-relative position (plate-aligned)
    tj = N_CANON / 2.0 + (ox - cx) / bw * D_CANON
    ti = N_CANON / 2.0 + (oy - cy) / bh * D_CANON
    ed = _sample(template, tj.ravel(), ti.ravel()).reshape(CROP_PX, CROP_PX)
    ev = (ed > 0)

    valid_px = fv & ev & (fd > 0)
    raw_h = np.where(valid_px, ed - fd, 0.0)

    # rim Z-offset: median height on the rim annulus (no food expected there)
    prel = np.sqrt(((ox - cx) / (bw / 2)) ** 2 + ((oy - cy) / (bh / 2)) ** 2)
    rim = valid_px & (prel > 0.85) & (prel < 1.0)
    offset = float(np.median(raw_h[rim])) if rim.sum() > 20 else 0.0
    h = np.clip(raw_h - offset, 0.0, None)
    h = np.where(valid_px, h, 0.0)

    # metric area per crop pixel (cm^2)
    mm_per_px = ((pw / bw) * (x2 - x1) / CROP_PX + (ph / bh) * (y2 - y1) / CROP_PX) / 2
    dA_cm2 = (mm_per_px ** 2) / 100.0
    vol_map = pm * (h / 10.0) * dA_cm2  # cm^3 per pixel (local volume map)

    diag = {
        "V_cm3": float(vol_map.sum()),
        "rim_offset_mm": offset,
        "food_area_soft_cm2": float((pm * dA_cm2).sum()),
        "mean_h_mm": float((h[valid_px]).mean()) if valid_px.any() else 0.0,
        "valid_px": int(valid_px.sum()),
        "mm_per_px": mm_per_px,
        "plate_type": ptype,
    }
    return vol_map.astype(np.float32), diag


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build crop-frame food volume maps")
    p.add_argument("--out-dir", default="/data/crops_volume",
                   help="where per-sample volume.npy + index.csv go")
    p.add_argument("--gt", default=str(SCRIPT_DIR.parents[2] /
                   "configs/nutrition/camera_ready/gt_by_sample.jsonl"))
    p.add_argument("--limit", type=int, default=0, help="0 = all")
    p.add_argument("--subsets", nargs="+",
                   default=["uniform_leftover", "ingredient_only", "ingredient_removed"])
    p.add_argument("--skip-noisy", type=int, default=1,
                   help="skip uniform noisy (it reuses the fixed V at load time)")
    p.add_argument("--save-maps", type=int, default=1)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    gt = {}
    for line in open(args.gt):
        r = json.loads(line); gt[r["sample_id"]] = r

    print("building empty templates ...")
    templates = build_templates()

    seg = FoodSegmenter()
    rows = []
    metas = sorted(CROPS.glob("*/*/meta.json"))
    n = 0
    for mp in metas:
        m = json.loads(mp.read_text())
        if m.get("subset") not in args.subsets:
            continue
        if args.skip_noisy and m.get("condition") == "noisy":
            continue  # noisy reuses the corresponding fixed V at load time
        ptype = m.get("plate_dims_mm", {}).get("type")
        if ptype not in templates:
            continue
        color, dpath = orig_paths(m)
        if not (color.exists() and dpath.exists()):
            continue
        depth, valid = load_depth(dpath)
        seg_prob = seg.prob(__import__("PIL.Image", fromlist=["Image"]).open(color))
        vol_map, diag = compute_volume(m, templates[ptype], seg_prob, depth, valid)
        sid = m["sample_id"]
        g = gt.get(m.get("gt_sample_id", sid)) or gt.get(sid)
        mass = float(g["remaining_mass_g"]) if g else None
        dens = (mass / diag["V_cm3"]) if (mass and diag["V_cm3"] > 1e-6) else None
        if args.save_maps:
            np.save(out / f"{sid}.npy", vol_map)
        rows.append({"sample_id": sid, "recipe_id": m["recipe_id"],
                     "plate_id": m.get("plate_id"), "leftover": m.get("leftover"),
                     "mass_gt_g": mass, "implied_density_g_per_cm3": dens, **diag})
        n += 1
        if n <= 12 or n % 100 == 0:
            print(f"[{n}] {sid[:40]:40s} V={diag['V_cm3']:6.1f}cm3 "
                  f"dens={dens if dens is None else round(dens,2)} "
                  f"rim={diag['rim_offset_mm']:.0f} meanH={diag['mean_h_mm']:.1f}")
        if args.limit and n >= args.limit:
            break

    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    dens = [r["implied_density_g_per_cm3"] for r in rows
            if r["implied_density_g_per_cm3"]]
    if dens:
        dens = np.array(dens)
        print(f"\nimplied_density g/cm3: n={len(dens)} "
              f"p10={np.percentile(dens,10):.2f} med={np.median(dens):.2f} "
              f"p90={np.percentile(dens,90):.2f}  (food ~0.3-1.2 expected)")
    print(f"[done] {n} volume maps -> {out}")


if __name__ == "__main__":
    main()

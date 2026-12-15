"""Pseudo-depth generation (Depth Anything V2) for the OmniFood8K-style
RGB + pseudo-RGB-D baseline.

For each plate-crop RGB (384x384), run Depth Anything V2 to estimate a pseudo
depth map, resized to 384x384, saved as <sid>.npy. The RGB-D two-stream model
(modality 'rgbd' with --depth-dir pointing here) then uses pseudo-depth instead
of the RealSense depth. Pseudo-depth is computed per image from its OWN RGB
(including noisy), reflecting the no-depth-sensor condition.

DA V2 outputs relative (inverse) depth; the loader z-scores per image, so the
relative scale is fine.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CROPS = Path("/data/crops")
DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Generate Depth Anything V2 pseudo-depth")
    p.add_argument("--out-dir", default="/data/crops/_pseudo_depth")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--size", type=int, default=384)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForDepthEstimation.from_pretrained(args.model).to(dev).eval()

    metas = sorted(CROPS.glob("*/*/meta.json"))
    n = 0
    for mp in metas:
        m = json.loads(mp.read_text())
        sid = m["sample_id"]
        rgb_path = mp.parent / "rgb.png"
        if not rgb_path.exists():
            continue
        img = Image.open(rgb_path).convert("RGB")
        inputs = proc(images=img, return_tensors="pt").to(dev)
        with torch.no_grad():
            pred = model(**inputs).predicted_depth  # (1, h, w)
        d = torch.nn.functional.interpolate(
            pred[None], size=(args.size, args.size), mode="bilinear",
            align_corners=False)[0, 0].float().cpu().numpy()
        np.save(out / f"{sid}.npy", d.astype(np.float32))
        n += 1
        if n <= 5 or n % 200 == 0:
            print(f"[{n}] {sid[:42]:42s} pseudo-depth {d.shape} "
                  f"min={d.min():.2f} max={d.max():.2f}")
        if args.limit and n >= args.limit:
            break
    print(f"[done] {n} pseudo-depth maps -> {out}")


if __name__ == "__main__":
    main()

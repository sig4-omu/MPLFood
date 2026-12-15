"""Leftover-rate estimation evaluation — held-out recipes, per setting, fold mean ± std.

Loads the per-fold checkpoints from train.py and evaluates each fold on its
held-out recipes' pre/post pairs. Overall and ingredient-wise metrics are
reported **separately**, and **per evaluation setting** — never merged
(benchmark rule). The setting of Table 5 is ``fixed`` (same-plate); the script
evaluates every setting that ``fp.test`` provides.

Writes metrics.json (per-fold + fold mean ± std), per-pair predictions CSV, and
pred-vs-GT scatter PNGs.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import common  # noqa: E402
import metrics as M  # noqa: E402
import pairs  # noqa: E402
from data import make_pair_dataset  # noqa: E402
from models import build_model  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Leftover-rate CV evaluation")
    p.add_argument("--crops-root", default="/data/crops")
    p.add_argument("--gt", default="configs/nutrition/camera_ready/gt_by_sample.jsonl")
    p.add_argument("--folds-file", default="configs/folds_5fold.json")
    p.add_argument("--recipe-map", default="configs/nutrition/camera_ready/recipe_foodcode_map.json")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ckpt-dir", required=True, help="dir with foldK_best.pt")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--volume-dir", default=None)
    p.add_argument("--depth-dir", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


@torch.no_grad()
def predict(model, loader, k_max, device):
    model.eval()
    ids, tt, tp, it, ip, mm = [], [], [], [], [], []
    for pre_rgb, pre_2, post_rgb, post_2, total, ing, mask, sid in loader:
        pre_rgb = pre_rgb.to(device, non_blocking=True)
        pre_2 = pre_2.to(device, non_blocking=True)
        post_rgb = post_rgb.to(device, non_blocking=True)
        post_2 = post_2.to(device, non_blocking=True)
        pt, pi = model(pre_rgb, pre_2, post_rgb, post_2)
        ids.extend(sid)
        tt.append(total.numpy().reshape(-1))
        tp.append(pt.cpu().numpy().reshape(-1))
        it.append(ing.numpy()); ip.append(pi.cpu().numpy()); mm.append(mask.numpy())
    z1 = np.zeros((0,)); zk = np.zeros((0, k_max))
    return (ids,
            np.concatenate(tt) if tt else z1, np.concatenate(tp) if tp else z1,
            np.concatenate(it) if it else zk, np.concatenate(ip) if ip else zk,
            np.concatenate(mm) if mm else zk)


def main(argv=None):
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA not available — leftover-rate estimation requires a GPU.")
    device = torch.device(args.device)

    repo_root = SCRIPT_DIR.parents[2]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    gt_path = repo_root / args.gt
    folds_path = repo_root / args.folds_file
    recipe_map_path = repo_root / args.recipe_map

    per_fold: dict[str, list] = {}
    viz: dict[str, dict] = {}
    pred_rows = []

    for fold in args.folds:
        ckpt = torch.load(ckpt_dir / f"fold{fold}_best.pt",
                          map_location=device, weights_only=False)
        k_max = ckpt["k_max"]
        model = build_model(k_max, modality=ckpt.get("model_type", "rgb"),
                            backbone=ckpt["backbone"], pretrained=False, dropout=0.0,
                            share_encoder=ckpt.get("share_encoder", True),
                            use_pre=ckpt.get("use_pre", True)).to(device)
        model.load_state_dict(ckpt["model"])

        fp = pairs.build_fold_pairs(
            fold, crops_root=Path(args.crops_root), gt_path=gt_path,
            folds_path=folds_path, recipe_map_path=recipe_map_path,
            cross_plate_ratio=0.0, n_val_recipes=0, seed=args.seed)

        for setting, recs in fp.test.items():
            if not recs:
                continue
            ds = make_pair_dataset(recs, ckpt["img_size"], train=False,
                                   modality=ckpt.get("model_type", "rgb"),
                                   k_max=k_max, volume_dir=args.volume_dir,
                                   depth_dir=args.depth_dir)
            loader = torch.utils.data.DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True)
            ids, tt, tp, it, ip, mm = predict(model, loader, k_max, device)
            res = M.compute_setting(tt, tp, it, ip, mm)
            res["fold"] = fold
            per_fold.setdefault(setting, []).append(res)
            v = viz.setdefault(setting, {"tt": [], "tp": [], "it": [], "ip": [], "mm": []})
            v["tt"].append(tt); v["tp"].append(tp)
            v["it"].append(it); v["ip"].append(ip); v["mm"].append(mm)
            for i, sid in enumerate(ids):
                k = int(mm[i].sum())
                pred_rows.append({
                    "fold": fold, "setting": setting, "post_sample_id": sid,
                    "gt_total": float(tt[i]), "pred_total": float(tp[i]),
                    "k": k,
                    "gt_ing": ";".join(f"{it[i][j]:.4f}" for j in range(k)),
                    "pred_ing": ";".join(f"{ip[i][j]:.4f}" for j in range(k)),
                })
            o, ing = res["overall"], res["ingredient"]
            print(f"[fold {fold}][{setting}] n={o['n']} "
                  f"MAE_total={o['mae']:.4f} MAE_ing={ing['mae']:.4f}")

    report = {"settings": {}}
    for setting, fr in per_fold.items():
        report["settings"][setting] = {
            "per_fold": fr, "aggregate": M.aggregate_folds(fr)}
    common.write_json(out_dir / "metrics.json", report)

    if pred_rows:
        cols = list(pred_rows[0].keys())
        with open(out_dir / "predictions.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader(); w.writerows(pred_rows)

    for setting, v in viz.items():
        tt = np.concatenate(v["tt"]); tp = np.concatenate(v["tp"])
        it = np.concatenate(v["it"]); ip = np.concatenate(v["ip"])
        mm = np.concatenate(v["mm"])
        save_pred_vs_gt(tt, tp, it, ip, mm, out_dir / f"pred_vs_gt_{setting}.png", setting)

    _print_main_table(report)
    print(f"[done] eval -> {out_dir}")


def save_pred_vs_gt(tt, tp, it, ip, mm, png_path: Path, setting: str):
    """Two-panel pred-vs-GT scatter: overall rate + masked ingredient rate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = mm.astype(bool)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, yt, yp, title in (
        (axes[0], tt, tp, "overall leftover rate"),
        (axes[1], it[sel], ip[sel], "ingredient leftover rate"),
    ):
        ax.scatter(yt, yp, s=8, alpha=0.4)
        ax.plot([0, 1], [0, 1], "r--", lw=1)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("GT"); ax.set_ylabel("pred"); ax.set_title(title)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"pred vs GT — {setting} (held-out, pooled folds)")
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


def _print_main_table(report):
    print("\n=== Main results (fixed) — fold mean ± std ===")
    main = report["settings"].get("fixed")
    if not main:
        print("(no fixed-setting results)")
        return
    agg = main["aggregate"]
    for level in ("overall", "ingredient"):
        mae, pmae = agg[level]["mae"], agg[level]["pmae"]
        print(f"  {level:11s} MAE {mae['mean']:.4f} ± {mae['std']:.4f}"
              f"   PMAE {pmae['mean']:.4f} ± {pmae['std']:.4f}")


if __name__ == "__main__":
    main()

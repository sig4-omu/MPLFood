"""Supervised nutrition estimation evaluation — held-out test subsets, fold mean ± std.

Loads the per-fold checkpoints produced by train.py and evaluates each fold on
its held-out recipes, separately for the three test conditions:
  * fixed              -> main evaluation
  * noisy              -> robustness
  * ingredient_removed -> non-uniform leftover (auxiliary)

Reports per-fold metrics and the aggregated fold mean ± std (the reported form),
plus a Mean-PMAE main-results line. Writes metrics.json + per-sample predictions.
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
from data import (  # noqa: E402
    TARGETS,
    TEST_CONDITIONS,
    build_fold_split,
    load_folds,
    load_records,
    load_recipe_ingredients,
    make_dataset,
)
from models import build_model  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Nutrition-estimation 5-fold CV evaluation")
    p.add_argument("--crops-root", default="/data/crops")
    p.add_argument("--gt", default="configs/nutrition/camera_ready/gt_by_sample.jsonl")
    p.add_argument("--folds-file", default="configs/folds_5fold.json")
    p.add_argument("--recipe-map", default="configs/nutrition/camera_ready/recipe_foodcode_map.json")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--n-val-recipes", type=int, default=4)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ckpt-dir", required=True, help="dir with foldK_best.pt")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--volume-dir", default=None,
                   help="dir with per-sample V maps (<sid>.npy) for rgbv models")
    p.add_argument("--depth-dir", default=None,
                   help="override depth with per-sample <sid>.npy (pseudo-depth)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


@torch.no_grad()
def predict(model, loader, stats, device):
    model.eval()
    ids, ys, ps = [], [], []
    for rgb, depth, y, sid in loader:
        rgb = rgb.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)
        pz = model(rgb, depth).cpu().numpy()
        p = common.destandardize(pz, stats)
        ids.extend(sid)
        ys.append(y.numpy())
        ps.append(p)
    y_true = np.concatenate(ys) if ys else np.zeros((0, len(TARGETS)))
    y_pred = np.concatenate(ps) if ps else np.zeros((0, len(TARGETS)))
    return ids, y_true, y_pred


def main(argv=None):
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA not available — nutrition estimation requires a GPU.")
    device = torch.device(args.device)

    repo_root = SCRIPT_DIR.parents[2]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)

    records = load_records(Path(args.crops_root), repo_root / args.gt)
    folds = load_folds(repo_root / args.folds_file)
    recipe_ing = load_recipe_ingredients(repo_root / args.recipe_map)

    # per-condition list of per-fold metric dicts
    per_fold = {c: [] for c in TEST_CONDITIONS}
    pred_rows = []
    # accumulate (y_true, y_pred) across folds per condition for visualizations
    viz_acc = {c: {"yt": [], "yp": []} for c in TEST_CONDITIONS}

    for fold in args.folds:
        ckpt_path = ckpt_dir / f"fold{fold}_best.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        stats = ckpt["target_stats"]
        model = build_model(
            ckpt.get("model_type", "rgb"), ckpt["backbone"], pretrained=False,
            dropout=0.0, depth_backbone=ckpt.get("depth_backbone", "resnet18"),
        ).to(device)
        model.load_state_dict(ckpt["model"])

        split = build_fold_split(
            fold, records, folds, recipe_ing,
            n_val_recipes=args.n_val_recipes, seed=args.seed,
        )
        for cond in TEST_CONDITIONS:
            recs = split.test[cond]
            if not recs:
                continue
            mt = ckpt.get("model_type", "rgb")
            ds = make_dataset(recs, ckpt["img_size"], train=False,
                              modality=mt,
                              volume_dir=args.volume_dir, depth_dir=args.depth_dir)
            loader = torch.utils.data.DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True,
            )
            ids, y_true, y_pred = predict(model, loader, stats, device)
            res = M.compute_all(y_true, y_pred)
            res["fold"] = fold
            per_fold[cond].append(res)
            viz_acc[cond]["yt"].append(y_true)
            viz_acc[cond]["yp"].append(y_pred)
            for sid, yt, yp in zip(ids, y_true, y_pred):
                row = {"fold": fold, "condition": cond, "sample_id": sid}
                for j, t in enumerate(TARGETS):
                    row[f"gt_{t}"] = float(yt[j])
                    row[f"pred_{t}"] = float(yp[j])
                pred_rows.append(row)
            print(f"[fold {fold}][{cond}] n={res['n']} "
                  f"mean_pmae={res['mean_pmae']:.4f}")

    # aggregate fold mean ± std per condition
    report = {"conditions": {}}
    for cond in TEST_CONDITIONS:
        if per_fold[cond]:
            report["conditions"][cond] = {
                "per_fold": per_fold[cond],
                "aggregate": M.aggregate_folds(per_fold[cond]),
            }
    common.write_json(out_dir / "metrics.json", report)

    # per-sample predictions CSV
    if pred_rows:
        cols = list(pred_rows[0].keys())
        with open(out_dir / "predictions.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(pred_rows)

    # visualizations: per-target pred-vs-GT scatter, one PNG per condition
    for cond in TEST_CONDITIONS:
        if viz_acc[cond]["yt"]:
            yt = np.concatenate(viz_acc[cond]["yt"])
            yp = np.concatenate(viz_acc[cond]["yp"])
            save_pred_vs_gt(yt, yp, out_dir / f"pred_vs_gt_{cond}.png", cond)

    # human-readable main results (fixed = main eval)
    _print_main_table(report)
    print(f"[done] eval -> {out_dir}")


def save_pred_vs_gt(y_true, y_pred, png_path: Path, cond: str):
    """5-panel pred-vs-GT scatter (one per target), pooled over folds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(4 * len(TARGETS), 4))
    for ax, j, name in zip(axes, range(len(TARGETS)), TARGETS):
        yt, yp = y_true[:, j], y_pred[:, j]
        ax.scatter(yt, yp, s=8, alpha=0.4)
        lo = float(min(yt.min(), yp.min()))
        hi = float(max(yt.max(), yp.max()))
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_xlabel("GT")
        ax.set_ylabel("pred")
        ax.set_title(name.replace("remaining_", ""))
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"pred vs GT — {cond} (held-out, pooled folds)")
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


def _print_main_table(report):
    print("\n=== Main results (fixed) — Mean PMAE, fold mean ± std ===")
    main = report["conditions"].get("fixed")
    if not main:
        print("(no fixed-condition results)")
        return
    agg = main["aggregate"]
    mp = agg["mean_pmae"]
    print(f"Mean PMAE: {mp['mean']:.4f} ± {mp['std']:.4f}  (n_folds={agg['n_folds']})")
    for t in TARGETS:
        pt = agg["per_target"][t]
        print(f"  {t:28s} PMAE {pt['pmae_mean']:.4f} ± {pt['pmae_std']:.4f}"
              f"   MAE {pt['mae_mean']:.2f} ± {pt['mae_std']:.2f}")


if __name__ == "__main__":
    main()

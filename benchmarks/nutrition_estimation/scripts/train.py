"""Supervised nutrition estimation training — recipe-level 5-fold CV, RGB baseline.

One invocation trains all requested folds. Per fold it:
  * builds the recipe-level split (data.build_fold_split),
  * standardizes targets with TRAIN statistics,
  * trains a backbone+head regressor (models.build_model),
  * monitors a val loss (if val recipes are reserved),
  * saves the best checkpoint, target stats, per-epoch loss curve PNG,
and at the end writes a config snapshot + git hash under ``--out-dir``.

Requires a GPU. The arguments of each paper run are in configs/experiments/<id>.yaml
(run them with scripts/run_experiment.py).

Eval on held-out test subsets is a separate step (eval.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import common  # noqa: E402
from data import (  # noqa: E402
    build_fold_split,
    load_folds,
    load_records,
    load_recipe_ingredients,
    make_dataset,
)
from models import build_model  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Nutrition-estimation 5-fold CV training")
    # data
    p.add_argument("--crops-root", default="/data/crops")
    p.add_argument("--gt", default="configs/nutrition/camera_ready/gt_by_sample.jsonl")
    p.add_argument("--folds-file", default="configs/folds_5fold.json")
    p.add_argument("--recipe-map", default="configs/nutrition/camera_ready/recipe_foodcode_map.json")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--n-val-recipes", type=int, default=4,
                   help="training recipes reserved per fold for val monitoring")
    # model
    p.add_argument("--model", default="rgb", choices=["rgb", "rgbd", "rgbv"],
                   help="rgb / rgbd fusion / rgbv the $M_V$-fusion models")
    p.add_argument("--backbone", default="resnet50")
    p.add_argument("--depth-backbone", default="resnet18",
                   choices=["resnet18", "smallcnn"],
                   help="2nd-stream encoder (depth or V): resnet18 / smallcnn")
    p.add_argument("--volume-dir", default=None,
                   help="dir with per-sample V maps (<sid>.npy) for --model rgbv")
    p.add_argument("--depth-dir", default=None,
                   help="override RealSense depth with per-sample <sid>.npy "
                        "(e.g. Depth Anything V2 pseudo-depth)")
    p.add_argument("--pretrained", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--img-size", type=int, default=224)
    # optim
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--loss", default="pmae", choices=["pmae", "smoothl1_std"],
                   help="pmae = mean-normalized L1 (metric-aligned); "
                        "smoothl1_std = SmoothL1 on standardized targets (legacy)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-workers", type=int, default=8)
    # io
    p.add_argument("--out-dir", required=True)
    p.add_argument("--spec", default=None,
                   help="optional spec YAML to snapshot into out-dir for provenance")
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_loss_curve(history, png_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(history["train"]) + 1)
    ax.plot(epochs, history["train"], label="train")
    if any(v is not None for v in history["val"]):
        ax.plot(epochs, history["val"], label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (SmoothL1, standardized targets)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


def save_per_target_curve(history, png_path: Path, title: str):
    """Plot per-target val relative L1 (PMAE-style) over epochs for diagnosis."""
    from data import TARGETS

    vpt = history.get("val_pt") or []
    if not vpt_has_data(vpt):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(vpt) + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    for j, name in enumerate(TARGETS):
        ys = [(row[j] if row is not None else None) for row in vpt]
        ax.plot(epochs, ys, label=name.replace("remaining_", ""))
    ax.set_xlabel("epoch")
    ax.set_ylabel("val relative L1 (PMAE-style)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


def vpt_has_data(vpt) -> bool:
    return any(row is not None for row in vpt)


def run_epoch(model, loader, stats, criterion, loss_mode, device, optimizer=None):
    """One epoch. Returns (avg_loss, per_target_pmae_list[5]).

    The optimized loss depends on ``loss_mode``:
      * ``pmae``         -> mean-normalized L1 (metric-aligned): per target
                            |pred_real - y| / mean_train(y_t), averaged over the 5
                            targets and the batch. Network predicts in standardized
                            space; we de-standardize inside the loss.
      * ``smoothl1_std`` -> SmoothL1 on z-standardized targets (legacy).
    Per-target PMAE-style error is always tracked for diagnostics, regardless of
    the optimized loss.
    """
    train = optimizer is not None
    model.train(train)
    mean = torch.tensor(stats["mean"], device=device, dtype=torch.float32)
    std = torch.tensor(stats["std"], device=device, dtype=torch.float32)
    denom = mean.clamp(min=1e-3)  # fixed per-target normalizer (train mean)
    total, n = 0.0, 0
    pt_sum = torch.zeros(len(stats["mean"]), device=device)
    for rgb, depth, y, _ in loader:
        rgb = rgb.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            pred = model(rgb, depth)  # standardized space
            pred_real = pred * std + mean
            rel = (pred_real - y).abs() / denom  # (B, 5), per-target relative L1
            if loss_mode == "pmae":
                loss = rel.mean()
            else:  # smoothl1_std
                loss = criterion(pred, (y - mean) / std)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total += loss.item() * rgb.size(0)
        pt_sum += rel.detach().sum(dim=0)
        n += rgb.size(0)
    n = max(n, 1)
    return total / n, (pt_sum / n).tolist()


def train_one_fold(fold, split, args, out_dir: Path, device) -> dict:
    stats = common.target_stats(split.train)
    common.write_json(out_dir / f"fold{fold}_target_stats.json", stats)

    train_ds = make_dataset(split.train, args.img_size, train=True,
                            modality=args.model, volume_dir=args.volume_dir,
                            depth_dir=args.depth_dir)
    val_ds = (make_dataset(split.val, args.img_size, train=False,
                           modality=args.model, volume_dir=args.volume_dir,
                           depth_dir=args.depth_dir)
              if split.val else None)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
    )
    val_loader = (
        torch.utils.data.DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        if val_ds else None
    )

    model = build_model(args.model, args.backbone, bool(args.pretrained),
                        args.dropout, depth_backbone=args.depth_backbone).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.SmoothL1Loss()

    history = {"train": [], "val": [], "train_pt": [], "val_pt": []}
    best_metric = float("inf")
    best_path = out_dir / f"fold{fold}_best.pt"
    monitor = "val" if val_loader is not None else "train"

    print(f"[fold {fold}] train={len(split.train)} val={len(split.val)} "
          f"test={ {k: len(v) for k, v in split.test.items()} }  loss={args.loss}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr, tr_pt = run_epoch(model, train_loader, stats, criterion, args.loss,
                              device, optimizer)
        if val_loader is not None:
            va, va_pt = run_epoch(model, val_loader, stats, criterion, args.loss, device)
        else:
            va, va_pt = None, None
        scheduler.step()
        history["train"].append(tr)
        history["val"].append(va)
        history["train_pt"].append(tr_pt)
        history["val_pt"].append(va_pt)
        cur = va if monitor == "val" else tr
        if cur < best_metric:
            best_metric = cur
            torch.save(
                {"model": model.state_dict(), "args": vars(args),
                 "fold": fold, "epoch": epoch, "target_stats": stats,
                 "model_type": args.model, "backbone": args.backbone,
                 "depth_backbone": args.depth_backbone, "img_size": args.img_size},
                best_path,
            )
        print(f"[fold {fold}] epoch {epoch:3d}/{args.epochs} "
              f"train={tr:.4f}" + (f" val={va:.4f}" if va is not None else "")
              + f"  ({time.time()-t0:.1f}s)")

    save_loss_curve(history, out_dir / f"fold{fold}_loss_curve.png",
                    f"{args.backbone} fold{fold} (loss={args.loss})")
    save_per_target_curve(history, out_dir / f"fold{fold}_pt_curve.png",
                          f"{args.backbone} fold{fold} per-target val PMAE")
    common.write_json(out_dir / f"fold{fold}_history.json", history)
    return {"fold": fold, "best_monitor": monitor, "best_metric": best_metric,
            "best_ckpt": str(best_path), "n_train": len(split.train),
            "n_val": len(split.val)}


def main(argv=None):
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA not available — nutrition estimation requires a GPU.")
    set_seed(args.seed)
    device = torch.device(args.device)

    repo_root = SCRIPT_DIR.parents[2]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # provenance
    common.write_json(out_dir / "config_snapshot.json", vars(args))
    (out_dir / "git_hash.txt").write_text(common.git_hash(repo_root) + "\n")
    if args.spec:
        spec_src = Path(args.spec)
        if not spec_src.is_absolute():
            spec_src = repo_root / spec_src
        if spec_src.exists():
            (out_dir / "spec_snapshot.yaml").write_text(
                spec_src.read_text(encoding="utf-8"), encoding="utf-8"
            )

    records = load_records(Path(args.crops_root), repo_root / args.gt)
    folds = load_folds(repo_root / args.folds_file)
    recipe_ing = load_recipe_ingredients(repo_root / args.recipe_map)

    summary = []
    for fold in args.folds:
        split = build_fold_split(
            fold, records, folds, recipe_ing,
            n_val_recipes=args.n_val_recipes, seed=args.seed,
        )
        summary.append(train_one_fold(fold, split, args, out_dir, device))

    common.write_json(out_dir / "train_summary.json",
                      {"folds": summary, "args": vars(args)})
    print(f"[done] trained folds {args.folds} -> {out_dir}")


if __name__ == "__main__":
    main()

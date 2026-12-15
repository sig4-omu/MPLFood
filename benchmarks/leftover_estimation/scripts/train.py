"""Leftover-rate estimation training — recipe-level CV, two-stream pre/post.

One invocation trains all requested folds. Per fold it:
  * builds the recipe-level pre/post pair split (pairs.build_fold_pairs), with an
    optional budget-fixed ``--cross-plate-ratio`` (training-only),
  * trains the two-stream leftover-rate regressor (models.build_model),
  * optimizes ``L = L_total + alpha * L_ing`` (masked L1 over [0,1] rates),
  * monitors val MAE (if val recipes are reserved),
  * saves the best checkpoint, per-epoch loss curve PNG + history,
and at the end writes a config snapshot + git hash under ``--out-dir``.

Requires a GPU. The arguments of each paper run are in configs/experiments/<id>.yaml
(run them with scripts/run_experiment.py). Held-out test evaluation (per setting)
is a separate step (eval.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import common  # noqa: E402
import pairs  # noqa: E402
from models import build_model  # noqa: E402
from data import make_pair_dataset  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Leftover-rate CV training")
    # data
    p.add_argument("--crops-root", default="/data/crops")
    p.add_argument("--gt", default="configs/nutrition/camera_ready/gt_by_sample.jsonl")
    p.add_argument("--folds-file", default="configs/folds_5fold.json")
    p.add_argument("--recipe-map", default="configs/nutrition/camera_ready/recipe_foodcode_map.json")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--n-val-recipes", type=int, default=4,
                   help="training recipes reserved per fold for val monitoring")
    p.add_argument("--cross-plate-ratio", type=float, default=0.0,
                   help="budget-fixed fraction of TRAIN pairs whose pre image is "
                        "swapped to a different plate (training-only; 0 disables)")
    # model
    p.add_argument("--model", default="rgb", choices=["rgb", "rgbd", "rgbv"],
                   help="rgb two-stream (main) / rgbd / rgbv (volume-proxy map, not in the paper)")
    p.add_argument("--backbone", default="resnet50",
                   help="CNN (resnet18/50, convnext_tiny) or Swin (swin_t)")
    p.add_argument("--share-encoder", type=int, default=1,
                   help="1 = pre/post share encoder weights")
    p.add_argument("--use-pre", type=int, default=1,
                   help="0 = post-only baseline (drop the pre reference stream)")
    p.add_argument("--volume-dir", default=None,
                   help="dir with per-sample V maps (<sid>.npy) for --model rgbv")
    p.add_argument("--depth-dir", default=None,
                   help="override RealSense depth with per-sample <sid>.npy")
    p.add_argument("--pretrained", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--img-size", type=int, default=224)
    # loss / optim
    p.add_argument("--alpha", type=float, default=1.0,
                   help="ingredient loss weight in L = L_total + alpha * L_ing")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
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


def global_k_max(recipe_map_path: Path, gt_path: Path) -> int:
    """Largest ingredient count over ALL recipes (fixed head dim across folds)."""
    gt = pairs.load_gt(gt_path)
    order = pairs.load_ingredient_order(recipe_map_path, gt)
    return max((len(v) for v in order.values()), default=0)


def save_loss_curve(history, png_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(history["train"]) + 1)
    ax.plot(epochs, history["train"], label="train loss")
    if any(v is not None for v in history["val"]):
        ax.plot(epochs, history["val"], label="val loss")
    if any(v is not None for v in history["val_mae_total"]):
        ax.plot(epochs, history["val_mae_total"], "--", label="val MAE_total")
    if any(v is not None for v in history["val_mae_ing"]):
        ax.plot(epochs, history["val_mae_ing"], "--", label="val MAE_ing")
    ax.set_xlabel("epoch")
    ax.set_ylabel("L1 (L_total + a*L_ing) / MAE")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


def run_epoch(model, loader, alpha, device, optimizer=None):
    """One epoch. Returns (avg_loss, mae_total, mae_ing).

    Loss = L_total + alpha * L_ing, both masked L1 on [0,1] rates. MAE_total and
    masked per-pair MAE_ingredient are tracked for monitoring (the eval script
    recomputes the reported metrics from saved predictions).
    """
    train = optimizer is not None
    model.train(train)
    tot_loss = tot_t = tot_i = 0.0
    n = n_ing = 0
    for pre_rgb, pre_2, post_rgb, post_2, total, ing, mask, _ in loader:
        pre_rgb = pre_rgb.to(device, non_blocking=True)
        pre_2 = pre_2.to(device, non_blocking=True)
        post_rgb = post_rgb.to(device, non_blocking=True)
        post_2 = post_2.to(device, non_blocking=True)
        total = total.to(device, non_blocking=True)
        ing = ing.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            pt, pi = model(pre_rgb, pre_2, post_rgb, post_2)
            l_total = (pt - total).abs().mean()
            msum = mask.sum().clamp(min=1.0)
            l_ing = ((pi - ing).abs() * mask).sum() / msum
            loss = l_total + alpha * l_ing
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        bs = pre_rgb.size(0)
        tot_loss += loss.item() * bs
        tot_t += l_total.item() * bs
        # per-pair masked MAE_ing accumulated by ingredient count
        tot_i += float(((pi - ing).abs() * mask).sum().item())
        n_ing += float(mask.sum().item())
        n += bs
    n = max(n, 1)
    return tot_loss / n, tot_t / n, (tot_i / n_ing if n_ing > 0 else float("nan"))


def train_one_fold(fold, fp, args, out_dir: Path, device, k_max: int) -> dict:
    train_ds = make_pair_dataset(fp.train, args.img_size, train=True,
                                 modality=args.model, k_max=k_max,
                                 volume_dir=args.volume_dir, depth_dir=args.depth_dir)
    val_ds = (make_pair_dataset(fp.val, args.img_size, train=False,
                                modality=args.model, k_max=k_max,
                                volume_dir=args.volume_dir, depth_dir=args.depth_dir)
              if fp.val else None)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=False)
    val_loader = (torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True) if val_ds else None)

    model = build_model(k_max, modality=args.model, backbone=args.backbone,
                        pretrained=bool(args.pretrained), dropout=args.dropout,
                        share_encoder=bool(args.share_encoder),
                        use_pre=bool(args.use_pre)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train": [], "val": [], "val_mae_total": [], "val_mae_ing": []}
    best_metric = float("inf")
    best_path = out_dir / f"fold{fold}_best.pt"
    n_cross = sum(r.cross_plate for r in fp.train)
    print(f"[fold {fold}] train={len(fp.train)} (cross={n_cross}) val={len(fp.val)} "
          f"test_fixed={len(fp.test.get('fixed', []))} alpha={args.alpha}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr, _, _ = run_epoch(model, train_loader, args.alpha, device, optimizer)
        if val_loader is not None:
            va, va_t, va_i = run_epoch(model, val_loader, args.alpha, device)
        else:
            va, va_t, va_i = None, None, None
        scheduler.step()
        history["train"].append(tr)
        history["val"].append(va)
        history["val_mae_total"].append(va_t)
        history["val_mae_ing"].append(va_i)
        cur = va if va is not None else tr
        if cur < best_metric:
            best_metric = cur
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "fold": fold, "epoch": epoch, "k_max": k_max,
                        "model_type": args.model, "backbone": args.backbone,
                        "use_pre": bool(args.use_pre),
                        "share_encoder": bool(args.share_encoder),
                        "img_size": args.img_size}, best_path)
        print(f"[fold {fold}] epoch {epoch:3d}/{args.epochs} train={tr:.4f}"
              + (f" val={va:.4f} val_MAE_total={va_t:.4f} val_MAE_ing={va_i:.4f}"
                 if va is not None else "") + f"  ({time.time()-t0:.1f}s)")

    save_loss_curve(history, out_dir / f"fold{fold}_loss_curve.png",
                    f"{args.backbone} fold{fold} cross={args.cross_plate_ratio}")
    common.write_json(out_dir / f"fold{fold}_history.json", history)
    return {"fold": fold, "best_metric": best_metric, "best_ckpt": str(best_path),
            "n_train": len(fp.train), "n_cross": n_cross, "n_val": len(fp.val)}


def main(argv=None):
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA not available — leftover-rate estimation requires a GPU.")
    set_seed(args.seed)
    device = torch.device(args.device)

    repo_root = SCRIPT_DIR.parents[2]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    common.write_json(out_dir / "config_snapshot.json", vars(args))
    (out_dir / "git_hash.txt").write_text(common.git_hash(repo_root) + "\n")
    if args.spec:
        spec_src = Path(args.spec)
        if not spec_src.is_absolute():
            spec_src = repo_root / spec_src
        if spec_src.exists():
            (out_dir / "spec_snapshot.yaml").write_text(
                spec_src.read_text(encoding="utf-8"), encoding="utf-8")

    gt_path = repo_root / args.gt
    folds_path = repo_root / args.folds_file
    recipe_map_path = repo_root / args.recipe_map
    k_max = global_k_max(recipe_map_path, gt_path)
    print(f"[k_max] {k_max}")

    summary = []
    for fold in args.folds:
        fp = pairs.build_fold_pairs(
            fold, crops_root=Path(args.crops_root), gt_path=gt_path,
            folds_path=folds_path, recipe_map_path=recipe_map_path,
            cross_plate_ratio=args.cross_plate_ratio,
            n_val_recipes=args.n_val_recipes, seed=args.seed)
        summary.append(train_one_fold(fold, fp, args, out_dir, device, k_max))

    common.write_json(out_dir / "train_summary.json",
                      {"folds": summary, "args": vars(args)})
    print(f"[done] trained folds {args.folds} -> {out_dir}")


if __name__ == "__main__":
    main()

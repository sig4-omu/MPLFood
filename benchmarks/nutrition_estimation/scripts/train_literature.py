"""Train the literature adaptations (Nutrition5k early fusion, OmniFood8K)."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import common
from data import (
    TARGETS,
    build_fold_split,
    load_folds,
    load_records,
    load_recipe_ingredients,
    make_dataset,
)
from literature_models import (
    build_literature_model,
    omni_alignment_loss,
)
from train import save_loss_curve, save_per_target_curve, set_seed


METHODS = (
    "nutrition5k_early_fusion",
    "omnifood8k_official",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--crops-root", default="/data/crops")
    p.add_argument("--gt", default="configs/nutrition/camera_ready/gt_by_sample.jsonl")
    p.add_argument("--folds-file", default="configs/folds_5fold.json")
    p.add_argument("--recipe-map", default="configs/nutrition/camera_ready/recipe_foodcode_map.json")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--n-val-recipes", type=int, default=4)
    p.add_argument("--depth-dir", default=None)
    p.add_argument(
        "--depth-normalization",
        choices=[
            "zscore", "minmax", "imagenet_minmax", "none"
        ],
                   default="zscore")
    p.add_argument("--augmentation", choices=["none", "standard"],
                   default="standard")
    p.add_argument("--img-size", type=int, required=True)
    p.add_argument("--pretrained", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--eta-min", type=float, default=0.0)
    p.add_argument(
        "--scheduler-t-max", type=int, default=None,
        help="cosine period; defaults to --epochs")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--spec", default=None)
    p.add_argument("--device", default="cuda")
    # OmniFood8K external checkout and official backbone weights.
    p.add_argument("--upstream-dir", default="third_party/OmniFood8K-food")
    p.add_argument("--swin-weights", default=None)
    p.add_argument("--convnext-weights", default=None)
    p.add_argument("--alignment-weight", type=float, default=0.1)
    p.add_argument("--task-priority-alpha", type=float, default=0.3)
    return p.parse_args(argv)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_implementation_manifest(repo_root: Path, args, output_dir: Path):
    relative_paths = [
        Path("benchmarks/nutrition_estimation/scripts/train_literature.py"),
        Path("benchmarks/nutrition_estimation/scripts/eval_literature.py"),
        Path("benchmarks/nutrition_estimation/scripts/literature_models.py"),
        Path("benchmarks/nutrition_estimation/scripts/data.py"),
        Path("benchmarks/nutrition_estimation/scripts/models.py"),
        Path("benchmarks/nutrition_estimation/scripts/metrics.py"),
        Path(args.gt),
        Path(args.folds_file),
        Path(args.recipe_map),
    ]
    if args.spec:
        relative_paths.append(Path(args.spec))
    hashes = {}
    for relative in relative_paths:
        path = relative if relative.is_absolute() else repo_root / relative
        hashes[str(relative)] = file_sha256(path)
    status = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain=v1"],
        text=True,
    )
    common.write_json(
        output_dir / "implementation_manifest.json",
        {"sha256": hashes, "git_status_porcelain": status.splitlines()})
    (output_dir / "git_status.txt").write_text(status, encoding="utf-8")


def model_kwargs(args):
    return {
        "pretrained": bool(args.pretrained),
        "dropout": args.dropout,
        "upstream_dir": args.upstream_dir,
        "swin_weights": args.swin_weights,
        "convnext_weights": args.convnext_weights,
    }


def build_optimizer(model, args):
    if args.method != "omnifood8k_official":
        return torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    backbone_lr = args.backbone_lr or args.lr * 0.1
    return torch.optim.Adam([
        {"params": model.rgb_backbone.parameters(), "lr": backbone_lr,
         "weight_decay": 1e-4},
        {"params": model.depth_backbone.parameters(), "lr": backbone_lr,
         "weight_decay": 1e-4},
        {"params": model.fusion.parameters(), "lr": args.lr,
         "weight_decay": 1e-5},
        {"params": model.depth_adapter.parameters(), "lr": args.lr},
        {"params": model.heads.parameters(), "lr": args.lr},
    ])


def run_epoch(
    model,
    loader,
    stats,
    args,
    device,
    *,
    optimizer=None,
    task_weights=None,
):
    training = optimizer is not None
    model.train(training)
    mean = torch.as_tensor(stats["mean"], device=device)
    std = torch.as_tensor(stats["std"], device=device)
    denom = mean.clamp(min=1e-3)
    # Recomputed for every fold rather than copying Nutrition5k's dataset means.
    mse_weights = (1.0 / denom.square())
    mse_weights = mse_weights * (len(TARGETS) / mse_weights.sum())
    total = 0.0
    count = 0
    per_target = torch.zeros(len(TARGETS), device=device)
    running_task_losses = torch.zeros(len(TARGETS), device=device)
    comp_totals: dict[str, float] = {"nutrition": 0.0, "alignment": 0.0}

    for batch_index, (rgb, depth, y, sample_ids) in enumerate(loader):
        rgb = rgb.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            if args.method == "omnifood8k_official":
                pred_z, fused_first = model(rgb, depth, return_aux=True)
            else:
                pred_z = model(rgb, depth)
            pred = pred_z * std + mean
            rel = (pred - y).abs() / denom

            if args.method == "omnifood8k_official":
                target_losses = rel.mean(dim=0)
                weights = task_weights.to(device)
                nutrition_component = (weights * target_losses).sum()
                alignment_component = omni_alignment_loss(fused_first)
                loss = nutrition_component + args.alignment_weight * alignment_component
                comp_totals["nutrition"] += float(nutrition_component.detach()) * rgb.shape[0]
                comp_totals["alignment"] += float(alignment_component.detach()) * rgb.shape[0]
            else:
                loss = rel.mean()

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if args.method == "omnifood8k_official":
                    # Follow the released DynamicTaskPrioritization schedule:
                    # update from running training losses every 30 batches and
                    # once at the end of the epoch.  The loss normalization
                    # remains MPLFood's fold-training-mean protocol.
                    running_task_losses += target_losses.detach()
                    if (
                        (batch_index + 1) % 30 == 0
                        or batch_index + 1 == len(loader)
                    ):
                        current = (
                            running_task_losses / (batch_index + 1)).cpu()
                        task_weights.mul_(1 - args.task_priority_alpha)
                        task_weights.add_(
                            args.task_priority_alpha * current)
                        task_weights.div_(
                            task_weights.sum().clamp(min=1e-8))
        total += float(loss.detach()) * rgb.shape[0]
        per_target += rel.detach().sum(0)
        count += rgb.shape[0]

    count = max(count, 1)
    components = {k: v / count for k, v in comp_totals.items() if v != 0.0}
    return total / count, (per_target / count).tolist(), components


def train_fold(
    fold, split, args, output_dir, device
):
    stats = common.target_stats(split.train)
    common.write_json(output_dir / f"fold{fold}_target_stats.json", stats)
    modality = "rgbd"

    def loader(records, training):
        dataset = make_dataset(
            records,
            args.img_size,
            train=training,
            modality=modality,
            depth_dir=args.depth_dir,
            depth_normalization=args.depth_normalization,
            augmentation=args.augmentation,
        )
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=training,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    train_loader = loader(split.train, True)
    val_loader = loader(split.val, False) if split.val else None
    model = build_literature_model(args.method, **model_kwargs(args)).to(device)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.scheduler_t_max or args.epochs,
        eta_min=args.eta_min)

    task_weights = torch.ones(len(TARGETS))

    history = {
        "train": [],
        "val": [],
        "train_pt": [],
        "val_pt": [],
        "task_weights": [],
        "train_components": [],
        "val_components": [],
    }
    best = float("inf")
    best_path = output_dir / f"fold{fold}_best.pt"
    print(
        f"[fold {fold}] method={args.method} train={len(split.train)} "
        f"val={len(split.val)} test={ {k: len(v) for k, v in split.test.items()} }")

    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_loss, train_pt, train_comp = run_epoch(
            model, train_loader, stats, args, device, optimizer=optimizer,
            task_weights=task_weights)
        if val_loader:
            val_loss, val_pt, val_comp = run_epoch(
                model, val_loader, stats, args, device,
                task_weights=task_weights)
        else:
            val_loss, val_pt, val_comp = None, None, {}
        scheduler.step()

        history["train"].append(train_loss)
        history["val"].append(val_loss)
        history["train_pt"].append(train_pt)
        history["val_pt"].append(val_pt)
        history["task_weights"].append(task_weights.tolist())
        history["train_components"].append(train_comp)
        history["val_components"].append(val_comp)
        monitor = float(np.mean(val_pt if val_pt is not None else train_pt))

        if monitor < best:
            best = monitor
            torch.save({
                "model": model.state_dict(),
                "args": vars(args),
                "fold": fold,
                "epoch": epoch,
                "target_stats": stats,
                "method": args.method,
                "model_kwargs": model_kwargs(args),
                "img_size": args.img_size,
                "depth_normalization": args.depth_normalization,
            }, best_path)
        print(
            f"[fold {fold}] epoch {epoch:3d}/{args.epochs} "
            f"train={train_loss:.4f}"
            + (f" val={val_loss:.4f}" if val_loss is not None else "")
            + f" monitor={monitor:.4f} ({time.time() - started:.1f}s)")

    save_loss_curve(
        history, output_dir / f"fold{fold}_loss_curve.png",
        f"{args.method} fold{fold}")
    save_per_target_curve(
        history, output_dir / f"fold{fold}_pt_curve.png",
        f"{args.method} fold{fold} per-target PMAE")
    common.write_json(output_dir / f"fold{fold}_history.json", history)
    return {"fold": fold, "best_metric": best, "best_ckpt": str(best_path)}


def main(argv=None):
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for literature-adaptation training")
    set_seed(args.seed)
    device = torch.device(args.device)
    repo_root = SCRIPT_DIR.parents[2]
    output_dir = Path(args.out_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    log_handle = (output_dir / "train.log").open("a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_handle)
    sys.stderr = Tee(sys.__stderr__, log_handle)
    common.write_json(output_dir / "config_snapshot.json", vars(args))
    (output_dir / "git_hash.txt").write_text(
        common.git_hash(repo_root) + "\n", encoding="utf-8")
    if args.spec:
        source = Path(args.spec)
        source = source if source.is_absolute() else repo_root / source
        (output_dir / "spec_snapshot.yaml").write_text(
            source.read_text(encoding="utf-8"), encoding="utf-8")
    write_implementation_manifest(repo_root, args, output_dir)

    records = load_records(Path(args.crops_root), repo_root / args.gt)
    folds = load_folds(repo_root / args.folds_file)
    recipe_ingredients = load_recipe_ingredients(repo_root / args.recipe_map)
    unresolved = [
        record.sample_id for record in records
        if record.subset == "ingredient_only" and record.ingredient is None]
    if unresolved:
        raise RuntimeError(
            "ingredient_only records without a resolved ingredient would make "
            f"the exclusion fail open ({len(unresolved)}): {unresolved[:10]}")
    summaries = []
    for fold in args.folds:
        split = build_fold_split(
            fold, records, folds, recipe_ingredients,
            n_val_recipes=args.n_val_recipes, seed=args.seed)
        summaries.append(train_fold(fold, split, args, output_dir, device))
    common.write_json(
        output_dir / "train_summary.json",
        {"folds": summaries, "args": vars(args)})


if __name__ == "__main__":
    main()

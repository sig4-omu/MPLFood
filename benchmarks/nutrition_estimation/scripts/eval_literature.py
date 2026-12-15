"""Evaluate the literature adaptations (Nutrition5k early fusion, OmniFood8K) without touching the other evaluators."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import common
import metrics as M
from data import (
    TARGETS,
    TEST_CONDITIONS,
    build_fold_split,
    load_folds,
    load_records,
    load_recipe_ingredients,
    make_dataset,
)
from eval import save_pred_vs_gt
from literature_models import build_literature_model
from train_literature import Tee


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--crops-root", default="/data/crops")
    p.add_argument("--gt", default="configs/nutrition/camera_ready/gt_by_sample.jsonl")
    p.add_argument("--folds-file", default="configs/folds_5fold.json")
    p.add_argument("--recipe-map", default="configs/nutrition/camera_ready/recipe_foodcode_map.json")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--n-val-recipes", type=int, default=4)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--depth-dir", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


@torch.no_grad()
def predict(model, loader, stats, device):
    model.eval()
    sample_ids, truths, predictions = [], [], []
    mean = torch.as_tensor(stats["mean"], device=device)
    std = torch.as_tensor(stats["std"], device=device)
    for rgb, depth, y, ids in loader:
        pred_z = model(
            rgb.to(device, non_blocking=True),
            depth.to(device, non_blocking=True))
        pred = pred_z * std + mean
        sample_ids.extend(ids)
        truths.append(y.numpy())
        predictions.append(pred.cpu().numpy())
    return sample_ids, np.concatenate(truths), np.concatenate(predictions)


def main(argv=None):
    args = parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for literature-adaptation evaluation")
    device = torch.device(args.device)
    repo_root = SCRIPT_DIR.parents[2]
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        raise SystemExit(
            f"refusing to overwrite existing evaluation directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_handle = (out_dir / "eval.log").open("a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_handle)
    sys.stderr = Tee(sys.__stderr__, log_handle)
    (out_dir / "eval_config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False),
        encoding="utf-8")

    records = load_records(Path(args.crops_root), repo_root / args.gt)
    folds = load_folds(repo_root / args.folds_file)
    recipe_ingredients = load_recipe_ingredients(repo_root / args.recipe_map)
    per_fold = {condition: [] for condition in TEST_CONDITIONS}
    pooled = {condition: {"true": [], "pred": []} for condition in TEST_CONDITIONS}
    rows = []

    for fold in args.folds:
        checkpoint = torch.load(
            ckpt_dir / f"fold{fold}_best.pt",
            map_location="cpu",
            weights_only=False)
        model = build_literature_model(
            checkpoint["method"], **checkpoint["model_kwargs"]).to(device)
        model.load_state_dict(checkpoint["model"])
        split = build_fold_split(
            fold, records, folds, recipe_ingredients,
            n_val_recipes=args.n_val_recipes, seed=args.seed)

        for condition in TEST_CONDITIONS:
            condition_records = split.test[condition]
            if not condition_records:
                continue
            dataset = make_dataset(
                condition_records,
                checkpoint["img_size"],
                train=False,
                modality="rgbd",
                depth_dir=args.depth_dir,
                depth_normalization=checkpoint.get(
                    "depth_normalization", "zscore"),
            )
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            ids, y_true, y_pred = predict(
                model, loader, checkpoint["target_stats"], device)
            result = M.compute_all(y_true, y_pred)
            result["fold"] = fold
            per_fold[condition].append(result)
            pooled[condition]["true"].append(y_true)
            pooled[condition]["pred"].append(y_pred)
            for sample_id, truth, prediction in zip(ids, y_true, y_pred):
                row = {
                    "fold": fold,
                    "condition": condition,
                    "sample_id": sample_id,
                }
                for index, target in enumerate(TARGETS):
                    row[f"gt_{target}"] = float(truth[index])
                    row[f"pred_{target}"] = float(prediction[index])
                rows.append(row)
            print(
                f"[fold {fold}][{condition}] n={result['n']} "
                f"mean_pmae={result['mean_pmae']:.4f}")

    report = {"conditions": {}}
    for condition in TEST_CONDITIONS:
        if per_fold[condition]:
            report["conditions"][condition] = {
                "per_fold": per_fold[condition],
                "aggregate": M.aggregate_folds(per_fold[condition]),
            }
            y_true = np.concatenate(pooled[condition]["true"])
            y_pred = np.concatenate(pooled[condition]["pred"])
            save_pred_vs_gt(
                y_true, y_pred,
                out_dir / f"pred_vs_gt_{condition}.png",
                condition)
    common.write_json(out_dir / "metrics.json", report)
    if rows:
        with open(out_dir / "predictions.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"[done] literature evaluation -> {out_dir}")


if __name__ == "__main__":
    main()

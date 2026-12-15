#!/usr/bin/env python3
"""Read-only preflight for the literature methods nutrition5k_rgbd and omnifood8k_pseudo_depth.

    python scripts/preflight_literature_methods.py [--require-omni-weights] [nutrition5k_rgbd] [omnifood8k_pseudo_depth]

Checks only what the selected experiments need (default: both).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("nutrition5k_rgbd", "omnifood8k_pseudo_depth")
OMNI_COMMIT = "a12dcc26d45a2a548f3a79ecde8f1e49c83470a3"
EXPECTED_WEIGHT_HASHES = {
    "convnext_small_22k_1k_384.pth":
        "e891e213cef59c33c099b502ec2adbad7e0d02b6c1ea2847127a3d0f00a88395",
    "swin_base_patch4_window12_384_22k.pth":
        "70812ab6b0a7a38712409d13976df9431632466eaacf991d5e90d9a1e91f3ab1",
}
DATA_ROOT = Path(os.environ.get("MPLFOOD_CROPS", "/data/crops"))
GT_PATH = ROOT / "configs/nutrition/camera_ready/gt_by_sample.jsonl"
FOLDS_PATH = ROOT / "configs/folds_5fold.json"
RECIPE_MAP_PATH = ROOT / "configs/nutrition/camera_ready/recipe_foodcode_map.json"


def fail(message):
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def check_data_and_splits(need_pseudo_depth):
    """Fail closed on missing inputs and any held-out-recipe/label leakage."""
    required_paths = (
        DATA_ROOT / "manifest.jsonl",
        GT_PATH,
        FOLDS_PATH,
        RECIPE_MAP_PATH,
    )
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        fail("missing dataset/config inputs: " + ", ".join(missing))

    script_dir = ROOT / "benchmarks/nutrition_estimation/scripts"
    sys.path.insert(0, str(script_dir))
    from data import (  # pylint: disable=import-outside-toplevel
        build_fold_split,
        load_folds,
        load_records,
        load_recipe_ingredients,
    )

    records = load_records(DATA_ROOT, GT_PATH)
    if not records:
        fail("no usable records were resolved")
    unresolved = [
        record.sample_id for record in records
        if record.subset == "ingredient_only" and record.ingredient is None]
    if unresolved:
        fail(
            "ingredient_only exclusion would fail open for "
            f"{len(unresolved)} records: {unresolved[:10]}")

    absent_rgb = [record.sample_id for record in records if not record.rgb.exists()]
    absent_depth = [record.sample_id for record in records if not record.depth.exists()]
    if absent_rgb or absent_depth:
        fail(
            f"missing crop files: rgb={len(absent_rgb)}, depth={len(absent_depth)}; "
            f"examples={(absent_rgb + absent_depth)[:10]}")

    pseudo_root = DATA_ROOT / "_pseudo_depth"
    absent_pseudo = [
        record.sample_id for record in records
        if need_pseudo_depth and not (pseudo_root / f"{record.sample_id}.npy").exists()]
    if absent_pseudo:
        fail(
            f"missing pseudo-depth for {len(absent_pseudo)} usable records: "
            f"{absent_pseudo[:10]}")

    folds = load_folds(FOLDS_PATH)
    recipe_ingredients = load_recipe_ingredients(RECIPE_MAP_PATH)

    expected_test_totals = {
        "fixed": 600,
        "noisy": 495,
        "ingredient_removed": 164,
    }
    observed_test_totals = {condition: 0 for condition in expected_test_totals}
    split_summary = {}
    for fold in range(5):
        split = build_fold_split(
            fold, records, folds, recipe_ingredients,
            n_val_recipes=4, seed=0)
        held_out = set(split.held_out_recipes)
        train_ids = {record.sample_id for record in split.train}
        val_ids = {record.sample_id for record in split.val}
        test_records = [
            record for condition in split.test.values() for record in condition]
        test_ids = {record.sample_id for record in test_records}
        if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
            fail(f"sample overlap detected in fold {fold}")
        leaked_recipes = {
            record.recipe_id for record in split.train
            if record.subset != "empty_plate" and record.recipe_id in held_out}
        if leaked_recipes:
            fail(f"held-out recipes in fold {fold} training: {leaked_recipes}")
        leaked_ingredients = {
            record.ingredient for record in split.train
            if record.subset == "ingredient_only"
            and record.ingredient in set(split.held_out_ingredients)}
        if leaked_ingredients:
            fail(
                f"held-out ingredient-only samples in fold {fold}: "
                f"{sorted(leaked_ingredients)}")
        wrong_test = {
            record.recipe_id for record in test_records
            if record.recipe_id not in held_out}
        if wrong_test:
            fail(f"non-held-out recipes in fold {fold} test: {wrong_test}")
        if len(split.test["fixed"]) != 120:
            fail(
                f"fold {fold} fixed has {len(split.test['fixed'])} records, "
                "expected 120")
        for condition in observed_test_totals:
            observed_test_totals[condition] += len(split.test[condition])
        split_summary[str(fold)] = {
            "held_out_recipes": sorted(held_out),
            "train": len(split.train),
            "val": len(split.val),
            "test": {
                condition: len(rows)
                for condition, rows in split.test.items()
            },
        }
    if observed_test_totals != expected_test_totals:
        fail(
            f"test totals are {observed_test_totals}, "
            f"expected {expected_test_totals}")
    print("Split audit: " + json.dumps(split_summary, sort_keys=True))
    print(
        f"Input audit: {len(records)} usable records; all RGB and sensor-depth files"
        + (" and pseudo-depth files" if need_pseudo_depth else "") + " are present")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-omni-weights", action="store_true",
        help="also require the two upstream ImageNet-22K backbone files")
    parser.add_argument("experiments", nargs="*", help=f"any of {', '.join(EXPERIMENTS)} (default: both)")
    args = parser.parse_args(argv)
    args.experiments = args.experiments or list(EXPERIMENTS)
    unknown = sorted(set(args.experiments) - set(EXPERIMENTS))
    if unknown:
        parser.error(f"unknown experiments: {unknown}")
    omni = "omnifood8k_pseudo_depth" in args.experiments

    check_data_and_splits(need_pseudo_depth=omni)

    if omni:
        checkout = ROOT / "third_party" / "OmniFood8K-food"
        if not (checkout / ".git").exists():
            fail(f"missing checkout: {checkout}; run scripts/fetch_literature_methods.sh")
        actual = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        if actual != OMNI_COMMIT:
            fail(f"OmniFood8K-food commit is {actual}, expected {OMNI_COMMIT}")

    for experiment in args.experiments:
        config_path = ROOT / "configs/experiments" / f"{experiment}.yaml"
        if not config_path.exists():
            fail(f"missing config: {config_path}")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if config["experiment_id"] != experiment:
            fail(f"experiment_id mismatch in {config_path}")
        train_args = config["train"]["args"]
        output = ROOT / train_args[train_args.index("--out-dir") + 1]
        if output.exists():
            fail(f"output already exists and will not be overwritten: {output}")

    required = (
        "torch", "torchvision", "transformers", "timm",
        "pytorch_wavelets", "pywt", "scipy")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        fail("missing Python packages in this environment: " + ", ".join(missing))

    weights = (
        ROOT / "third_party/OmniFood8K-food/pth/"
        "swin_base_patch4_window12_384_22k.pth",
        ROOT / "third_party/OmniFood8K-food/pth/"
        "convnext_small_22k_1k_384.pth",
    )
    if not omni:
        pass
    elif args.require_omni_weights:
        absent = [str(path) for path in weights if not path.exists()]
        if absent:
            fail("missing OmniFood8K backbone weights: " + ", ".join(absent))
        import hashlib
        for path in weights:
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            expected = EXPECTED_WEIGHT_HASHES[path.name]
            if digest != expected:
                fail(
                    f"checksum mismatch for {path}: {digest}, expected {expected}")
    else:
        for path in weights:
            print(f"Omni weight {'OK' if path.exists() else 'PENDING'}: {path}")

    print("Preflight OK: " + ", ".join(args.experiments))


if __name__ == "__main__":
    main()

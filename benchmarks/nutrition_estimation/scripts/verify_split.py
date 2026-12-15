"""Read-only sanity check of the nutrition estimation recipe-level fold split.

Verifies the most error-prone part of the pipeline WITHOUT any training:
per-fold train/val/test counts, leakage assertions, ingredient-level exclusion,
and target sanity. Reads the crop manifest + GT only (no model, no GPU, no writes).

    python benchmarks/nutrition_estimation/scripts/verify_split.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from data import (  # noqa: E402
    TARGETS,
    TEST_CONDITIONS,
    build_fold_split,
    load_folds,
    load_records,
    load_recipe_ingredients,
)

REPO = SCRIPT_DIR.parents[2]
CROPS = Path("/data/crops")
GT = REPO / "configs/nutrition/camera_ready/gt_by_sample.jsonl"
FOLDS = REPO / "configs/folds_5fold.json"
RMAP = REPO / "configs/nutrition/camera_ready/recipe_foodcode_map.json"


def main():
    records = load_records(CROPS, GT)
    folds = load_folds(FOLDS)
    recipe_ing = load_recipe_ingredients(RMAP)
    print(f"total usable records: {len(records)}")

    fails = 0
    for fold in sorted(folds):
        split = build_fold_split(fold, records, folds, recipe_ing,
                                 n_val_recipes=4, seed=0)
        held = set(split.held_out_recipes)
        held_ing = set(split.held_out_ingredients)

        train_ids = {r.sample_id for r in split.train}
        val_ids = {r.sample_id for r in split.val}
        test_ids = {r.sample_id for c in TEST_CONDITIONS for r in split.test[c]}

        n_test = {c: len(split.test[c]) for c in TEST_CONDITIONS}
        n_empty = sum(1 for r in split.train if r.subset == "empty_plate")
        n_ing = sum(1 for r in split.train if r.subset == "ingredient_only")
        n_unif = sum(1 for r in split.train if r.subset == "uniform_leftover")
        print(f"\nfold {fold}: held_out={split.held_out_recipes}")
        print(f"  held_out_ingredients ({len(held_ing)}): {sorted(held_ing)}")
        print(f"  train={len(split.train)} (uniform={n_unif} ingredient_only={n_ing} "
              f"empty={n_empty})  val={len(split.val)}  test={n_test}")

        # --- leakage assertions ---
        def check(name, ok):
            nonlocal fails
            if not ok:
                fails += 1
                print(f"  [FAIL] {name}")

        # 1. no held-out recipe appears in train/val (except empty_plate, fold-exempt)
        bad_train_recipe = [r.sample_id for r in split.train
                            if r.recipe_id in held and r.subset != "empty_plate"]
        check("no held-out recipe in train (non-empty)", not bad_train_recipe)

        # 2. train/test disjoint by sample_id
        check("train ∩ test == ∅", train_ids.isdisjoint(test_ids))
        check("val ∩ test == ∅", val_ids.isdisjoint(test_ids))
        check("train ∩ val == ∅", train_ids.isdisjoint(val_ids))

        # 3. no held-out ingredient appears in train ingredient_only
        bad_ing = [r.sample_id for r in split.train
                   if r.subset == "ingredient_only" and r.ingredient in held_ing]
        check("held-out ingredients excluded from train ingredient_only", not bad_ing)

        # 4. test contains only held-out recipes
        bad_test = [r.sample_id for c in TEST_CONDITIONS for r in split.test[c]
                    if r.recipe_id not in held]
        check("test contains only held-out recipes", not bad_test)

        # 5. empty_plate are all-zero targets
        bad_zero = [r.sample_id for r in split.train
                    if r.subset == "empty_plate" and r.targets.any()]
        check("empty_plate targets are all zero", not bad_zero)

        # target sanity on train
        ys = np.stack([r.targets for r in split.train])
        print("  train target means: " +
              ", ".join(f"{t.replace('remaining_','')}={ys[:,j].mean():.1f}"
                        for j, t in enumerate(TARGETS)))

    print(f"\n{'ALL CHECKS PASSED' if fails == 0 else f'{fails} CHECK(S) FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

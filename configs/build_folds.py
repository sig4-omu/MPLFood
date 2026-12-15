#!/usr/bin/env python3
"""Recipe-level K-fold split, stratified by each recipe's full-serving kcal so the
folds are not skewed in nutrition/portion size (nutrition estimation evaluates unseen recipes, so
the split MUST be by recipe — no recipe appears in two folds).

Basis per recipe = mean remaining_calories_kcal over its uniform_leftover 100%
samples (the full dish). Recipes are sorted by that and snake-assigned to folds,
which balances the per-fold kcal sums. Deterministic (no randomness).

  python configs/build_folds.py            # K=5
Output: configs/folds_5fold.json  (by_fold + by_recipe + provenance)
"""
import json, os, collections, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(HERE, "nutrition/camera_ready/gt_by_sample.jsonl")
K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
OUT = os.path.join(HERE, f"folds_{K}fold.json")

rows = [json.loads(l) for l in open(GT)]
recipes = sorted({r["recipe_id"] for r in rows if r.get("recipe_id")})

# representative full-serving kcal per recipe (uniform 100%, mean over plates)
kcal = {}
for rc in recipes:
    full = [r["remaining_calories_kcal"] for r in rows
            if r["recipe_id"] == rc and r["subset"] == "uniform_leftover"
            and str(r.get("leftover")) == "100" and not r["flags"]]
    allk = [r["remaining_calories_kcal"] for r in rows if r["recipe_id"] == rc and not r["flags"]]
    kcal[rc] = statistics.mean(full) if full else (statistics.mean(allk) if allk else 0.0)

# snake assignment over recipes sorted by kcal -> balanced fold sums
order = sorted(recipes, key=lambda rc: -kcal[rc])
by_fold = collections.defaultdict(list)
f, step = 0, 1
for rc in order:
    by_fold[f].append(rc)
    f += step
    if f == K: f, step = K - 1, -1
    elif f < 0: f, step = 0, 1

by_recipe = {rc: fold for fold, rcs in by_fold.items() for rc in rcs}
fold_sum = {fold: round(sum(kcal[rc] for rc in rcs), 1) for fold, rcs in by_fold.items()}

out = {
    "n_folds": K, "level": "recipe", "n_recipes": len(recipes),
    "basis": "mean remaining_calories_kcal of uniform_leftover 100% (full serving), stratified snake",
    "deterministic": True,
    "by_fold": {str(fold): sorted(rcs) for fold, rcs in sorted(by_fold.items())},
    "fold_kcal_sum": {str(k): v for k, v in sorted(fold_sum.items())},
    "by_recipe": dict(sorted(by_recipe.items())),
    "note": "Supervised settings: each fold holds out its recipes (including their ingredient_only captures).",
}
json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)
print(f"recipes: {len(recipes)}  K={K}")
for fold, rcs in sorted(by_fold.items()):
    print(f"  fold {fold} ({len(rcs)} recipes, kcal_sum {fold_sum[fold]}): {sorted(rcs)}")
print(f"wrote {OUT}")

"""Leftover-rate estimation pre/post pair construction + recipe-level fold split.

This module turns the plate-crop manifest + nutrition GT + the shared 5-fold
recipe split into per-fold **pre/post pair** lists with derived leftover-rate
labels, and exposes the records the leftover-rate data loader / training loop consume.

It mirrors the nutrition estimation ``data.py`` design (modality-agnostic records, recipe-level
split, sample_id as the join key) but the unit is a **pair** rather than a single
crop.

Benchmark rules implemented here (see ``docs/metric_definitions.md``):

* **Label from measured weight, not the capture target %.** For a post crop at
  (recipe r, plate p, leftover level l), the rate is relative to that **same
  plate's** 100% serving:
    - ``total_leftover_rate  = mass(post) / mass(pre_100_same_plate)``
    - ``ingredient_rates[k]  = per_ing_g(post)[k] / per_ing_g(pre_100)[k]``
  Rates are clipped to ``[0, 1]`` (measurement noise can push slightly outside).
* **Ingredient order / K** come from ``recipe_foodcode_map`` target order,
  restricted to ingredients that GT actually weighs (drops out-of-scope items
  like ``salmon_skin`` / garnish ``white_sesame`` that have no GT mass).
* **Recipe-level split**: a held-out fold's recipes never appear in training
  (any subset). Test pairs come only from held-out recipes; train pairs only
  from training recipes.
* **Test pairs are always same-plate fixed** (the realistic pre/post setting).
* **Cross-plate (training-only, budget-fixed scheme B)**: the set of *post*
  crops (and thus the pair count and the labels) is held fixed; a fraction
  ``cross_plate_ratio`` of training pairs have their *pre reference image*
  swapped to a **different plate's** 100% serving of the same recipe. This keeps
  the total #pairs equal across the same-plate / +cross-plate conditions (so a
  gain is plate-invariance, not extra data). Swap choice is deterministic in
  ``seed``.

Default condition is ``fixed`` uniform_leftover (the setting of Table 5).

Design decisions
----------------
* **Label denominator = the post crop's own plate 100% (main).** pre and the
  rate denominator come from the *same* plate, so the rate is physically exact.
  For a cross-plate training pair only the *pre image* is swapped (label
  unchanged), which means the displayed reference and the denominator differ by
  the plates' measurement noise (a few %); the full serving is a shared recipe
  target, so this is within tolerance.
* **0% (empty plate) excluded from the main post levels.** ``empty_plate`` was
  added partway through collection and covers only 17/25 recipes (8 have none),
  so including a 0% post level would make pair counts uneven across recipes and
  break the budget-fixed cross-plate balance (the whole point is to remove the
  data-quantity confound).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Leftover capture levels present in GT (the "%" is a capture target only; the
# label value is recomputed from measured weight). 100 is the pre reference.
PRE_LEVEL = "100"
# 0% (empty) intentionally excluded from main: partial empty coverage (17/25
# recipes) would unbalance pair counts. See module docstring "Design decisions".
POST_LEVELS = ("075", "050", "025")

_SID_LEVEL_RE = re.compile(r"_uniform_(\d{3})_fixed$")


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass
class PairRecord:
    """One pre/post pair with a derived leftover-rate label.

    The label is always defined by the *post* crop's own plate (the physical
    leftover relative to that plate's full serving). For a cross-plate training
    pair the *pre image* is a different plate's 100% serving, but the label is
    unchanged -- the model must still output the post plate's true rate from a
    mismatched reference, which is the plate-invariance signal.
    """

    recipe_id: str
    ingredients: tuple[str, ...]          # GT-backed ingredient order, length K
    # post (defines the label and the plate)
    post_sid: str
    post_plate: str
    post_level: str
    post_rgb: Path
    post_depth: Path
    # pre reference (same plate by default; different plate iff cross_plate)
    pre_sid: str
    pre_plate: str
    pre_rgb: Path
    pre_depth: Path
    # labels (clipped to [0, 1])
    total_rate: float
    ingredient_rates: np.ndarray          # shape (K,), float32
    cross_plate: bool = False


@dataclass
class FoldPairs:
    fold: int
    held_out_recipes: list[str]
    train: list[PairRecord] = field(default_factory=list)
    val: list[PairRecord] = field(default_factory=list)
    test: dict[str, list[PairRecord]] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Loading raw inputs
# --------------------------------------------------------------------------- #
def load_gt(gt_path: Path) -> dict[str, dict]:
    """sample_id -> GT row (gt_by_sample.jsonl)."""
    gt: dict[str, dict] = {}
    with open(gt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            gt[row["sample_id"]] = row
    return gt


def load_manifest(crops_root: Path, manifest_name: str = "manifest.jsonl") -> dict[str, dict]:
    """sample_id -> manifest entry (resolved rgb/depth crop paths)."""
    crops_root = Path(crops_root)
    man: dict[str, dict] = {}
    with open(crops_root / manifest_name) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            man[m["sample_id"]] = m
    return man


def load_folds(folds_path: Path) -> dict[int, list[str]]:
    """fold index -> list of recipe_ids (shared with nutrition estimation)."""
    data = json.loads(Path(folds_path).read_text())
    return {int(k): list(v) for k, v in data["by_fold"].items()}


def load_ingredient_order(
    recipe_map_path: Path, gt: dict[str, dict]
) -> dict[str, tuple[str, ...]]:
    """recipe_id -> ingredient order (recipe_map order ∩ GT-weighed ingredients).

    The canonical order is the ``recipe_foodcode_map`` target order; ingredients
    that never appear in any GT ``per_ingredient_g`` for that recipe (out-of-GT
    scope, e.g. skin / garnish seasoning) are dropped so every reported rate is
    GT-backed.
    """
    data = json.loads(Path(recipe_map_path).read_text())["recipes"]
    # collect the union of GT-weighed ingredients per recipe
    gt_keys: dict[str, set[str]] = {}
    for row in gt.values():
        if row["subset"] != "uniform_leftover":
            continue
        gt_keys.setdefault(row["recipe_id"], set()).update(
            (row.get("per_ingredient_g") or {}).keys()
        )
    out: dict[str, tuple[str, ...]] = {}
    for recipe_id, info in data.items():
        order = list((info.get("targets") or {}).keys())
        present = gt_keys.get(recipe_id, set())
        out[recipe_id] = tuple(k for k in order if k in present)
    return out


# --------------------------------------------------------------------------- #
# Label derivation
# --------------------------------------------------------------------------- #
def _level_from_sid(sid: str) -> str | None:
    m = _SID_LEVEL_RE.search(sid)
    return m.group(1) if m else None


def _rates(pre_row: dict, post_row: dict, ingredients: tuple[str, ...]) -> tuple[float, np.ndarray]:
    """Derive (total_rate, ingredient_rates) from measured weights, clipped [0,1]."""
    pre_mass = float(pre_row["remaining_mass_g"])
    total = float(post_row["remaining_mass_g"]) / pre_mass if pre_mass > 0 else 0.0
    pre_ing = pre_row.get("per_ingredient_g") or {}
    post_ing = post_row.get("per_ingredient_g") or {}
    rates = np.zeros(len(ingredients), dtype=np.float32)
    for i, k in enumerate(ingredients):
        denom = float(pre_ing.get(k, 0.0))
        # a missing post key means that ingredient is fully gone -> rate 0
        rates[i] = float(post_ing.get(k, 0.0)) / denom if denom > 0 else 0.0
    total = min(max(total, 0.0), 1.0)
    np.clip(rates, 0.0, 1.0, out=rates)
    return total, rates


# --------------------------------------------------------------------------- #
# Pair index
# --------------------------------------------------------------------------- #
def _valid_label(row: dict) -> bool:
    """Reject corrupt GT rows that would inject false rate=0 labels.

    Some captures have no recorded total (``singledish:no_total`` flag ->
    ``remaining_mass_g == 0`` and empty ``per_ingredient_g``); using them as a
    pre/post member would fabricate a 0 weight / 0 rate. Per-ingredient zeros
    with a valid total are kept (legitimate full consumption of one ingredient,
    e.g. recipe_17 at low leftover levels).
    """
    if float(row.get("remaining_mass_g", 0.0)) <= 0:
        return False
    if not (row.get("per_ingredient_g") or {}):
        return False
    if "singledish:no_total" in (row.get("flags") or []):
        return False
    return True


def _index_uniform_fixed(
    gt: dict[str, dict], manifest: dict[str, dict]
) -> dict[tuple[str, str, str], dict]:
    """(recipe_id, plate_id, level) -> GT row, for uniform_leftover/fixed crops
    that also have a resolvable crop in the manifest and a valid label."""
    idx: dict[tuple[str, str, str], dict] = {}
    skipped = 0
    for sid, row in gt.items():
        if row["subset"] != "uniform_leftover":
            continue
        level = _level_from_sid(sid)
        if level is None or sid not in manifest:
            continue
        if not _valid_label(row):
            skipped += 1
            continue
        idx[(row["recipe_id"], row["plate_id"], level)] = row
    if skipped:
        print(f"[pairs] skipped {skipped} uniform/fixed crops with corrupt labels "
              f"(mass<=0 / no per-ingredient / no_total flag)")
    return idx


def _make_record(
    pre_row: dict, post_row: dict, ingredients: tuple[str, ...],
    manifest: dict[str, dict], crops_root: Path, *, cross_plate: bool,
) -> PairRecord:
    total, rates = _rates(pre_row, post_row, ingredients)
    pre_m = manifest[pre_row["sample_id"]]
    post_m = manifest[post_row["sample_id"]]
    return PairRecord(
        recipe_id=post_row["recipe_id"],
        ingredients=ingredients,
        post_sid=post_row["sample_id"],
        post_plate=post_row["plate_id"],
        post_level=_level_from_sid(post_row["sample_id"]),
        post_rgb=crops_root / post_m["rgb"],
        post_depth=crops_root / post_m["depth"],
        pre_sid=pre_row["sample_id"],
        pre_plate=pre_row["plate_id"],
        pre_rgb=crops_root / pre_m["rgb"],
        pre_depth=crops_root / pre_m["depth"],
        total_rate=total,
        ingredient_rates=rates,
        cross_plate=cross_plate,
    )


def build_fold_pairs(
    fold: int,
    *,
    crops_root: Path,
    gt_path: Path,
    folds_path: Path,
    recipe_map_path: Path,
    cross_plate_ratio: float = 0.0,
    n_val_recipes: int = 0,
    seed: int = 0,
) -> FoldPairs:
    """Build train/val/test pre/post pairs for one held-out fold.

    * ``cross_plate_ratio`` (train only): fraction of training pairs whose pre
      reference image is swapped to a different plate's 100% serving of the same
      recipe (budget-fixed scheme B; total pair count unchanged). 0 disables.
    * ``n_val_recipes``: training recipes deterministically reserved for the val
      set (loss-curve / monitoring only), removed from train. 0 disables.
    * Test pairs are same-plate fixed only (key ``"fixed"``).
    """
    crops_root = Path(crops_root)
    gt = load_gt(gt_path)
    manifest = load_manifest(crops_root)
    folds = load_folds(folds_path)
    ing_order = load_ingredient_order(recipe_map_path, gt)
    idx = _index_uniform_fixed(gt, manifest)

    held_out = list(folds[fold])
    held_set = set(held_out)
    all_recipes = sorted({r for v in folds.values() for r in v})
    train_recipes = sorted(set(all_recipes) - held_set)

    rng = np.random.default_rng(seed)
    val_recipes: set[str] = set()
    if n_val_recipes > 0:
        perm = rng.permutation(len(train_recipes))
        val_recipes = {train_recipes[i] for i in perm[:n_val_recipes]}

    out = FoldPairs(fold=fold, held_out_recipes=held_out, test={"fixed": []})

    # plates available per recipe (for cross-plate swapping)
    plates_by_recipe: dict[str, list[str]] = {}
    for (r, p, lv) in idx:
        if lv == PRE_LEVEL:
            plates_by_recipe.setdefault(r, [])
            if p not in plates_by_recipe[r]:
                plates_by_recipe[r].append(p)

    def _emit(recipe: str) -> list[PairRecord]:
        recs: list[PairRecord] = []
        ings = ing_order.get(recipe, ())
        for plate in plates_by_recipe.get(recipe, []):
            pre = idx.get((recipe, plate, PRE_LEVEL))
            if pre is None:
                continue
            for level in POST_LEVELS:
                post = idx.get((recipe, plate, level))
                if post is None:
                    continue
                recs.append(_make_record(pre, post, ings, manifest, crops_root,
                                         cross_plate=False))
        return recs

    # ---- test: held-out recipes, same-plate fixed ----
    for r in held_out:
        out.test["fixed"].extend(_emit(r))

    # ---- train / val: training recipes, same-plate fixed ----
    train_pairs: list[PairRecord] = []
    for r in train_recipes:
        recs = _emit(r)
        if r in val_recipes:
            out.val.extend(recs)
        else:
            train_pairs.extend(recs)

    # ---- cross-plate swap (training-only, budget-fixed) ----
    if cross_plate_ratio > 0 and train_pairs:
        n_swap = int(round(cross_plate_ratio * len(train_pairs)))
        swap_idx = set(rng.permutation(len(train_pairs))[:n_swap].tolist())
        for i in sorted(swap_idx):
            rec = train_pairs[i]
            others = [p for p in plates_by_recipe.get(rec.recipe_id, [])
                      if p != rec.post_plate]
            if not others:
                continue
            alt_plate = others[rng.integers(len(others))]
            alt_pre = idx.get((rec.recipe_id, alt_plate, PRE_LEVEL))
            if alt_pre is None:
                continue
            post_row = gt[rec.post_sid]
            train_pairs[i] = _make_record(alt_pre, post_row, rec.ingredients,
                                          manifest, crops_root, cross_plate=True)
    out.train = train_pairs
    return out

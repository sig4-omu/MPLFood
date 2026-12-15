"""Supervised nutrition estimation data loading + recipe-level fold split.

This module turns the plate-crop manifest + nutrition GT + 5-fold split into
per-fold train/val/test record lists, and exposes a torch ``Dataset`` over them.

It is intentionally modality-agnostic at the record level (each record knows its
``rgb`` / ``depth`` paths and its 5 nutrition targets); the first baseline
(ResNet-50, RGB-only) only reads ``rgb``, but RGB-D / $M_V$ fusion can reuse the
same split + records later.

Key benchmark rules implemented here:

* Split is **recipe-level**: a held-out fold's recipes are fully removed from
  training.
* **Ingredient-level exclusion**: an ``ingredient_only`` sample is dropped from
  training whenever its single ingredient is used by ANY held-out recipe, so
  the held-out recipes' ingredients stay appearance-unseen.
* ``empty_plate`` / ``stain-only`` are **fold-exempt zero-nutrition negatives**:
  routed by ``subset == empty_plate`` (NOT by recipe_id, which would leak the
  102 ``recipe_XX_..._empty_optional`` empties into a held-out test fold), always
  available for training, targets are all 0.
* Main experiment training data = training recipes' ``uniform_leftover fixed``
  + filtered ``ingredient_only`` + ``empty_plate``. ``noisy`` and
  ``ingredient_removed`` are **test-only** (held-out recipes).
* GT linkage: ``noisy`` crops have no GT row of their own; they reuse the GT of
  the corresponding ``fixed`` capture (same physical leftover). ``empty_plate``
  has no GT row -> synthesized zeros.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Fixed target order. Everything downstream (metrics, model head) relies on it.
TARGETS = (
    "remaining_mass_g",
    "remaining_calories_kcal",
    "remaining_fat_g",
    "remaining_carbohydrate_g",
    "remaining_protein_g",
)
N_TARGETS = len(TARGETS)

# Test subsets reported separately for held-out recipes.
TEST_CONDITIONS = ("fixed", "noisy", "ingredient_removed")


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass
class Record:
    """One usable crop with resolved nutrition targets."""

    sample_id: str
    recipe_id: str
    subset: str
    condition: str | None
    rgb: Path
    depth: Path
    targets: np.ndarray  # shape (N_TARGETS,), float32
    ingredient: str | None = None  # only for ingredient_only


@dataclass
class FoldSplit:
    fold: int
    held_out_recipes: list[str]
    held_out_ingredients: list[str]
    train: list[Record] = field(default_factory=list)
    val: list[Record] = field(default_factory=list)
    # test split keyed by condition (fixed / noisy / ingredient_removed)
    test: dict[str, list[Record]] = field(default_factory=dict)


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


def load_folds(folds_path: Path) -> dict[int, list[str]]:
    """fold index -> list of recipe_ids."""
    data = json.loads(Path(folds_path).read_text())
    return {int(k): list(v) for k, v in data["by_fold"].items()}


def load_recipe_ingredients(recipe_map_path: Path) -> dict[str, set[str]]:
    """recipe_id -> set of ingredient_ids (the regression-relevant targets)."""
    data = json.loads(Path(recipe_map_path).read_text())
    out: dict[str, set[str]] = {}
    for recipe_id, info in data["recipes"].items():
        out[recipe_id] = set((info.get("targets") or {}).keys())
    return out


def _zeros() -> np.ndarray:
    return np.zeros(N_TARGETS, dtype=np.float32)


def _targets_from_gt(row: dict) -> np.ndarray:
    return np.array([float(row[t]) for t in TARGETS], dtype=np.float32)


def _resolve_gt(rec: dict, gt: dict[str, dict]) -> dict | str | None:
    """Resolve a manifest entry to a GT row.

    Returns a GT dict, the sentinel ``"ZERO"`` (zero-nutrition empty plate),
    or ``None`` when the crop should be skipped (no resolvable GT / out of scope).
    """
    subset = rec["subset"]
    if subset == "empty_plate":
        return "ZERO"
    if subset == "skin_leftover":  # skin is out of GT scope
        return None
    sid = rec["gt_sample_id"]
    if sid in gt:
        return gt[sid]
    # noisy captures share the corresponding fixed capture's GT
    if rec.get("condition") == "noisy":
        cand = re.sub(r"_noisy(_noise_\d+)?$", "_fixed", sid)
        if cand in gt:
            return gt[cand]
    return None


def load_records(
    crops_root: Path,
    gt_path: Path,
    *,
    manifest_name: str = "manifest.jsonl",
) -> list[Record]:
    """Read the crop manifest, resolve GT, and return usable Records.

    Crops whose GT cannot be resolved (out-of-scope skin, missing rows) are
    skipped. ``empty_plate`` crops get all-zero targets.
    """
    crops_root = Path(crops_root)
    gt = load_gt(gt_path)
    records: list[Record] = []
    skipped = 0
    with open(crops_root / manifest_name) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            resolved = _resolve_gt(m, gt)
            if resolved is None:
                skipped += 1
                continue
            if resolved == "ZERO":
                targets = _zeros()
                ingredient = None
            else:
                targets = _targets_from_gt(resolved)
                per_ing = resolved.get("per_ingredient_g") or {}
                ingredient = (
                    next(iter(per_ing)) if m["subset"] == "ingredient_only" and per_ing else None
                )
            records.append(
                Record(
                    sample_id=m["sample_id"],
                    recipe_id=m["recipe_id"],
                    subset=m["subset"],
                    condition=m.get("condition"),
                    rgb=crops_root / m["rgb"],
                    depth=crops_root / m["depth"],
                    targets=targets,
                    ingredient=ingredient,
                )
            )
    if skipped:
        print(f"[data] resolved {len(records)} crops, skipped {skipped} (no GT / out of scope)")
    return records


# --------------------------------------------------------------------------- #
# Fold split
# --------------------------------------------------------------------------- #
def build_fold_split(
    fold: int,
    records: list[Record],
    fold_recipes: dict[int, list[str]],
    recipe_ingredients: dict[str, set[str]],
    *,
    n_val_recipes: int = 0,
    seed: int = 0,
) -> FoldSplit:
    """Build train/val/test for one held-out fold per the benchmark rules.

    ``n_val_recipes`` training recipes are deterministically reserved for
    validation (monitoring + loss curve only); their ``uniform_leftover fixed``
    crops become the val set and are removed from train. Set 0 to disable val.
    """
    held_out = list(fold_recipes[fold])
    held_set = set(held_out)
    held_ingredients: set[str] = set()
    for r in held_out:
        held_ingredients |= recipe_ingredients.get(r, set())

    split = FoldSplit(
        fold=fold,
        held_out_recipes=held_out,
        held_out_ingredients=sorted(held_ingredients),
        test={c: [] for c in TEST_CONDITIONS},
    )

    # Choose validation recipes deterministically from the training recipes.
    train_recipes = sorted(set(fold_recipes_all(fold_recipes)) - held_set)
    val_recipes: set[str] = set()
    if n_val_recipes > 0:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train_recipes))
        val_recipes = {train_recipes[i] for i in perm[:n_val_recipes]}

    for rec in records:
        sub, cond, rid = rec.subset, rec.condition, rec.recipe_id

        # ---- test: held-out recipes only ----
        if rid in held_set:
            if sub == "uniform_leftover" and cond == "fixed":
                split.test["fixed"].append(rec)
            elif sub == "uniform_leftover" and cond == "noisy":
                split.test["noisy"].append(rec)
            elif sub == "ingredient_removed":
                split.test["ingredient_removed"].append(rec)
            # held-out ingredient_only / empties are not evaluated here
            # (empties handled below as fold-exempt train negatives)
            if sub != "empty_plate":
                continue

        # ---- empty_plate: fold-exempt zero-nutrition negatives, always train ----
        if sub == "empty_plate":
            split.train.append(rec)
            continue

        # ---- ingredient_only: drop if its ingredient is used by a held recipe ----
        if sub == "ingredient_only":
            if rec.ingredient is not None and rec.ingredient in held_ingredients:
                continue
            split.train.append(rec)
            continue

        # ---- uniform_leftover fixed of training recipes ----
        if sub == "uniform_leftover" and cond == "fixed":
            if rid in val_recipes:
                split.val.append(rec)
            else:
                split.train.append(rec)
            continue

        # noisy / ingredient_removed of training recipes are test-only -> drop.

    return split


def fold_recipes_all(fold_recipes: dict[int, list[str]]) -> list[str]:
    out: list[str] = []
    for v in fold_recipes.values():
        out.extend(v)
    return out


# --------------------------------------------------------------------------- #
# Torch Dataset (lazy import so the module is usable without torch)
# --------------------------------------------------------------------------- #
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


# Fixed per-pixel volume scale for log1p normalization of the V map (cm^3/px).
# V magnitude is the signal (more food -> larger V), so V is NOT per-image
# normalized; it is log-compressed by a fixed constant shared train/eval.
V_LOG_SCALE = 0.01


def make_dataset(records, img_size: int, train: bool, modality: str = "rgb",
                 volume_dir=None, depth_dir=None, depth_normalization: str = "zscore",
                 augmentation: str = "standard"):
    """Build a torch Dataset over Records.

    modality:
      * ``rgb``  -> (rgb[3,H,W], placeholder[1], y[5], sid)
      * ``rgbd`` -> (rgb[3,H,W], depth[1,H,W], y[5], sid)   raw RealSense depth
      * ``rgbv`` -> (rgb[3,H,W], V[1,H,W], y[5], sid)        fixed-derived volume map

    The second stream (depth or V) shares the slot, so the model/train/eval code
    is modality-agnostic. Geometric aug (resize + hflip) is applied jointly to
    RGB and the second stream; ColorJitter is RGB-only.

    Depth: per-image z-score over valid pixels by default (absolute depth varies
    with camera). ``depth_normalization="minmax"`` is available for literature
    adaptations that consume relative monocular depth.
    V: log1p(V / V_LOG_SCALE), a FIXED scale so volume magnitude is preserved.
    V lookup routes noisy -> the corresponding fixed V (volume_construction.md)
    and empty_plate -> zeros; a missing V map -> zeros.
    """
    import random as _random
    import re as _re
    from pathlib import Path as _Path

    import numpy as _np
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image
    from torchvision import transforms

    color_jitter = transforms.ColorJitter(0.2, 0.2, 0.2, 0.02) if train else None
    want_depth = modality == "rgbd"
    want_vol = modality == "rgbv"
    vol_root = _Path(volume_dir) if volume_dir else None
    # depth_dir overrides the RealSense crop depth with another per-sample source
    # (e.g. Depth Anything V2 pseudo-depth, keyed by <sid>.npy).
    depth_root = _Path(depth_dir) if depth_dir else None
    if depth_normalization not in {"zscore", "minmax", "imagenet_minmax", "none"}:
        raise ValueError(
            "depth_normalization must be one of: zscore, minmax, imagenet_minmax, none")
    if augmentation not in {"none", "standard"}:
        raise ValueError("augmentation must be one of: none, standard")

    def _resize1(t):
        return torch.nn.functional.interpolate(
            t[None, None], size=(img_size, img_size), mode="nearest")[0]

    def _depth_path(rec):
        if depth_root is not None:
            return depth_root / f"{rec.sample_id}.npy"
        return rec.depth

    def _load_depth(path) -> torch.Tensor:
        if not _Path(path).exists():
            return torch.zeros(1, img_size, img_size)
        d = _np.load(path).astype("float32")
        t = _resize1(torch.from_numpy(d))
        valid = t > 0
        if valid.any():
            v = t[valid]
            if depth_normalization == "zscore":
                t = (t - v.mean()) / (v.std() + 1e-6)
            elif depth_normalization in {"minmax", "imagenet_minmax"}:
                t = (t - v.min()) / (v.max() - v.min() + 1e-6)
            t[~valid] = 0.0
        if depth_normalization == "imagenet_minmax":
            t = t.repeat(3, 1, 1)
            mean = t.new_tensor(_IMAGENET_MEAN)[:, None, None]
            std = t.new_tensor(_IMAGENET_STD)[:, None, None]
            t = (t - mean) / std
        return t

    def _load_volume(rec) -> torch.Tensor:
        if rec.subset == "empty_plate" or vol_root is None:
            return torch.zeros(1, img_size, img_size)
        vid = rec.sample_id
        if rec.condition == "noisy":  # reuse the corresponding fixed V
            vid = _re.sub(r"_noisy(_noise_\d+)?$", "_fixed", vid)
        p = vol_root / f"{vid}.npy"
        if not p.exists():
            return torch.zeros(1, img_size, img_size)
        v = _np.load(p).astype("float32")
        t = _resize1(torch.from_numpy(v)).clamp(min=0.0)
        return torch.log1p(t / V_LOG_SCALE)

    class _DS(torch.utils.data.Dataset):
        def __init__(self, recs):
            self.recs = list(recs)

        def __len__(self):
            return len(self.recs)

        def __getitem__(self, i):
            r = self.recs[i]
            rgb = Image.open(r.rgb).convert("RGB")
            rgb = TF.resize(rgb, [img_size, img_size])
            if want_depth:
                second = _load_depth(_depth_path(r))
            elif want_vol:
                second = _load_volume(r)
            else:
                second = torch.zeros(1)

            if train and augmentation != "none":
                if _random.random() < 0.5:
                    rgb = TF.hflip(rgb)
                    if want_depth or want_vol:
                        second = TF.hflip(second)
                if augmentation == "standard":
                    rgb = color_jitter(rgb)

            rgb = TF.to_tensor(rgb)
            rgb = TF.normalize(rgb, _IMAGENET_MEAN, _IMAGENET_STD)
            y = torch.from_numpy(r.targets)
            return rgb, second, y, r.sample_id

    return _DS(records)

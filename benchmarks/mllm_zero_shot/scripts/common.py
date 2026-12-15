"""Shared utilities for Zero-shot MLLM estimation.

The zero-shot setting evaluates MLLM stability across plates.  The helpers here keep
the inference manifest separate from labels so prompts cannot accidentally leak
ground-truth mass, calories, leftover rate, or ingredient weights.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PRIORS = ("no_prior", "menu_only", "volume_only", "menu_volume")

_LEVEL_RE = re.compile(r"_(?:uniform|only_[^/]+|removed_[^/]+)_(\d{3})(?:_|$)")
_ONLY_RE = re.compile(r"_only_(.+)_(\d{3})(?:_|$)")
_REMOVED_RE = re.compile(r"_removed_(.+)_(\d{3})(?:_|$)")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    gt_sample_id: str
    recipe_id: str
    plate_id: str
    subset: str
    leftover: str
    ingredient_state: str
    condition: str
    image_path: Path
    gt_mass_g: float
    gt_kcal: float


@dataclass(frozen=True)
class MenuInfo:
    recipe_id: str
    recipe_name: str | None
    ingredients: tuple[str, ...]
    ingredient_names: tuple[str, ...]


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def load_gt(gt_path: Path) -> dict[str, dict]:
    return {row["sample_id"]: row for row in read_jsonl(gt_path)}


def load_crop_manifest(crops_root: Path, manifest_name: str = "manifest.jsonl") -> dict[str, dict]:
    return {row["sample_id"]: row for row in read_jsonl(Path(crops_root) / manifest_name)}


def _level_from_row(row: dict) -> str | None:
    val = row.get("leftover")
    if val is not None:
        return str(val)
    m = _LEVEL_RE.search(str(row.get("sample_id", "")))
    return m.group(1) if m else None


def fixed_gt_sample_id(sample_id: str) -> str:
    """Map noisy captures to the fixed sample that carries the physical GT."""
    return re.sub(r"_noisy(?:_noise_\d+)?$", "_fixed", str(sample_id))


def ingredient_state_from_sample(sample_id: str, subset: str | None) -> str:
    """Return the ingredient condition encoded in non-uniform sample ids."""
    sid = str(sample_id)
    if subset == "ingredient_only":
        m = _ONLY_RE.search(sid)
        return m.group(1) if m else "UNKNOWN"
    if subset == "ingredient_removed":
        m = _REMOVED_RE.search(sid)
        return m.group(1) if m else "UNKNOWN"
    return ""


def volume_lookup_key(recipe_id: str, subset: str, leftover: str, ingredient_state: str = "") -> tuple[str, str, str, str]:
    return (str(recipe_id), str(subset), str(leftover), str(ingredient_state or ""))


def _valid_gt(row: dict) -> bool:
    if float(row.get("remaining_mass_g", 0.0)) <= 0:
        return False
    if float(row.get("remaining_calories_kcal", 0.0)) <= 0:
        return False
    if "singledish:no_total" in (row.get("flags") or []):
        return False
    return True


def load_mllm_samples(
    crops_root: Path,
    gt_path: Path,
    *,
    conditions: tuple[str, ...] = ("fixed",),
    subsets: tuple[str, ...] = ("uniform_leftover",),
    levels: tuple[str, ...] = ("100", "075", "050", "025"),
    manifest_name: str = "manifest.jsonl",
) -> list[Sample]:
    """Join crop manifest and nutrition GT into plate-crop samples.

    Only positive-mass, positive-kcal rows are returned.  Empty-plate samples are
    deliberately outside the default main setting because coverage is
    partial and mean-based CV is undefined near zero.
    """
    crops_root = Path(crops_root)
    gt = load_gt(gt_path)
    manifest = load_crop_manifest(crops_root, manifest_name)
    want_levels = set(levels)
    want_conditions = set(conditions)
    out: list[Sample] = []
    for sid, m in manifest.items():
        subset = str(m.get("subset") or "")
        if subset not in set(subsets):
            continue
        cond = str(m.get("condition") or "fixed")
        if cond not in want_conditions:
            continue
        level = _level_from_row(m)
        if level not in want_levels:
            continue
        gt_id = fixed_gt_sample_id(str(m.get("gt_sample_id") or sid))
        ingredient_state = ingredient_state_from_sample(gt_id, subset)
        row = gt.get(gt_id)
        if row is None or not _valid_gt(row):
            continue
        out.append(
            Sample(
                sample_id=sid,
                gt_sample_id=gt_id,
                recipe_id=str(row["recipe_id"]),
                plate_id=str(row["plate_id"]),
                subset=subset,
                leftover=level,
                ingredient_state=ingredient_state,
                condition=cond,
                image_path=crops_root / m["rgb"],
                gt_mass_g=float(row["remaining_mass_g"]),
                gt_kcal=float(row["remaining_calories_kcal"]),
            )
        )
    return sorted(
        out,
        key=lambda s: (s.condition, s.subset, s.recipe_id, s.leftover, s.ingredient_state, s.plate_id, s.sample_id),
    )


def load_menu_map(recipe_map_path: Path) -> dict[str, MenuInfo]:
    data = json.loads(Path(recipe_map_path).read_text())
    out: dict[str, MenuInfo] = {}
    for recipe_id, info in (data.get("recipes") or {}).items():
        targets = info.get("targets") or {}
        ingredient_ids = []
        ingredient_names = []
        for ing_id, ing in targets.items():
            ingredient_ids.append(str(ing_id))
            ingredient_names.append(str(ing.get("name") or ing_id))
        out[recipe_id] = MenuInfo(
            recipe_id=recipe_id,
            recipe_name=info.get("name"),
            ingredients=tuple(ingredient_ids),
            ingredient_names=tuple(ingredient_names),
        )
    return out


def load_volume_table(path: Path | None) -> dict[tuple[str, str, str, str], dict]:
    """Load optional scalar volume prior by (recipe_id, subset, leftover, ingredient_state).

    Accepted formats are JSONL and CSV.  Required columns/keys are
    ``recipe_id`` and ``leftover`` plus one of ``volume_ml``, ``volume_cm3``,
    ``volume``, ``volume_value``, or ``mean_volume``.  The volume unit is read
    from ``volume_unit`` when present and otherwise defaults to ``cm3``.
    """
    if path is None:
        return {}
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = read_jsonl(path)
    out: dict[tuple[str, str, str, str], dict] = {}
    for row in rows:
        recipe_id = str(row["recipe_id"])
        subset = str(row.get("subset") or "uniform_leftover")
        leftover = str(row["leftover"])
        ingredient_state = str(row.get("ingredient_state") or "")
        value = None
        unit = str(row.get("volume_unit") or "cm3")
        for key in ("volume_ml", "volume_cm3", "volume", "volume_value", "mean_volume"):
            if key in row and row[key] not in (None, ""):
                value = float(row[key])
                if key == "volume_ml":
                    unit = "mL"
                elif key == "volume_cm3":
                    unit = "cm3"
                break
        if value is None:
            raise ValueError(f"volume row lacks a volume value: {row}")
        out[volume_lookup_key(recipe_id, subset, leftover, ingredient_state)] = {"value": value, "unit": unit}
    return out


def build_prompt(
    *,
    prior: str,
    menu: MenuInfo | None,
    volume: dict | None,
) -> str:
    """Build a leakage-safe zero-shot prompt for one prior setting."""
    if prior not in PRIORS:
        raise ValueError(f"unknown prior: {prior}")
    wants_menu = prior in ("menu_only", "menu_volume")
    wants_volume = prior in ("volume_only", "menu_volume")

    lines = [
        "Estimate the remaining food in the plate-cropped image.",
        "Return strict JSON only with keys: total_mass_g, total_energy_kcal.",
        "Do not include explanations or extra keys.",
    ]
    if wants_menu:
        if menu is None:
            raise ValueError("menu prior requested but menu metadata is missing")
        recipe_label = menu.recipe_name or menu.recipe_id
        ingredients = ", ".join(menu.ingredient_names or menu.ingredients)
        lines.append(f"Menu information: dish={recipe_label}; known ingredients={ingredients}.")
        lines.append("Ingredient weights are not provided.")
    else:
        lines.append("No menu name or ingredient list is provided.")

    if wants_volume:
        if volume is None:
            raise ValueError("volume prior requested but volume metadata is missing")
        lines.append(
            f"Geometric prior: estimated total food volume={volume['value']:.6g} {volume['unit']}."
        )
        lines.append("Mass, calories, and leftover rate are not provided.")
    else:
        lines.append("No geometric volume prior is provided.")
    return "\n".join(lines)

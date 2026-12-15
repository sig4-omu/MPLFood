"""Build the scalar volume priors of the MLLM prompts from the fixed-camera volume maps.

The zero-shot setting does not use per-sample mass, calories, leftover rate, or density in the
prompt.  This converter intentionally reads only the geometry-derived ``V_cm3``
column from the volume index of build_volume.py and emits the multi-plate averaged scalar
``Vbar_{recipe,leftover}`` described in ``docs/volume_construction.md``.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from common import ingredient_state_from_sample


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Aggregate the build_volume.py index.csv into scalar Vbar priors."
    )
    p.add_argument(
        "--volume-index",
        type=Path,
        default=Path("/data/crops/_volume_maps/index.csv"),
        help="build_volume.py index.csv with sample_id, recipe_id, plate_id, leftover, V_cm3.",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--format", choices=("jsonl", "csv"), default="jsonl")
    p.add_argument("--levels", default="100,075,050,025")
    p.add_argument(
        "--subsets",
        default="uniform_leftover,ingredient_only,ingredient_removed",
        help="Comma-separated subsets to aggregate.",
    )
    p.add_argument(
        "--min-plates",
        type=int,
        default=1,
        help="Minimum number of fixed plates required per recipe/leftover group.",
    )
    return p.parse_args()


def _subset_from_sample(sample_id: str) -> str:
    if "_uniform_" in sample_id:
        return "uniform_leftover"
    if "_only_" in sample_id:
        return "ingredient_only"
    if "_removed_" in sample_id:
        return "ingredient_removed"
    return "unknown"


def _is_fixed_volume_row(row: dict) -> bool:
    sample_id = str(row.get("sample_id", ""))
    subset = _subset_from_sample(sample_id)
    return subset in {"ingredient_only", "ingredient_removed"} or sample_id.endswith("_fixed")


def _read_groups(path: Path, levels: set[str], subsets: set[str]):
    groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        required = {"sample_id", "recipe_id", "plate_id", "leftover", "V_cm3"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{path} is missing columns: {sorted(missing)}")
        for row in reader:
            leftover = str(row["leftover"])
            if leftover not in levels:
                continue
            subset = _subset_from_sample(str(row["sample_id"]))
            if subset not in subsets:
                continue
            if not _is_fixed_volume_row(row):
                continue
            value = float(row["V_cm3"])
            if value <= 0:
                continue
            ingredient_state = ingredient_state_from_sample(str(row["sample_id"]), subset)
            groups[(str(row["recipe_id"]), subset, leftover, ingredient_state)].append(
                {
                    "sample_id": str(row["sample_id"]),
                    "plate_id": str(row["plate_id"]),
                    "volume_cm3": value,
                }
            )
    return groups


def _build_rows(groups, min_plates: int, source: Path) -> list[dict]:
    rows: list[dict] = []
    for (recipe_id, subset, leftover, ingredient_state), vals in sorted(groups.items()):
        plate_ids = sorted({v["plate_id"] for v in vals})
        if len(plate_ids) < min_plates:
            continue
        volumes = [v["volume_cm3"] for v in vals]
        volume_mean = mean(volumes)
        volume_std = pstdev(volumes) if len(volumes) > 1 else 0.0
        rows.append(
            {
                "recipe_id": recipe_id,
                "subset": subset,
                "leftover": leftover,
                "ingredient_state": ingredient_state,
                "volume_cm3": volume_mean,
                "volume_unit": "cm3",
                "n_plates": len(plate_ids),
                "n_rows": len(vals),
                "plate_ids": ",".join(plate_ids),
                "volume_std_cm3": volume_std,
                "volume_cv": volume_std / volume_mean if volume_mean > 0 else None,
                "source": str(source),
                "construction": "fixed-derived multi-plate mean Vbar keyed by subset/ingredient_state; see docs/volume_construction.md",
            }
        )
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "recipe_id",
        "subset",
        "leftover",
        "ingredient_state",
        "volume_cm3",
        "volume_unit",
        "n_plates",
        "n_rows",
        "plate_ids",
        "volume_std_cm3",
        "volume_cv",
        "source",
        "construction",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    levels = {x.strip() for x in args.levels.split(",") if x.strip()}
    subsets = {x.strip() for x in args.subsets.split(",") if x.strip()}
    groups = _read_groups(args.volume_index, levels, subsets)
    rows = _build_rows(groups, args.min_plates, args.volume_index)
    if args.format == "csv":
        _write_csv(args.out, rows)
    else:
        _write_jsonl(args.out, rows)
    summary = {
        "out": str(args.out),
        "n_rows": len(rows),
        "levels": sorted(levels),
        "min_plates": args.min_plates,
        "subsets": sorted(subsets),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

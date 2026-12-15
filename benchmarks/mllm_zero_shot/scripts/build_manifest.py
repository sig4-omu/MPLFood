"""Build MLLM inference manifests and label files.

This script prepares zero-shot MLLM inputs.  It does not call any model.  The inference manifest intentionally
excludes ground-truth mass/calories; labels are written to a separate file for
metric computation after predictions are produced.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import (
    PRIORS,
    build_prompt,
    load_menu_map,
    load_mllm_samples,
    load_volume_table,
    volume_lookup_key,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build MLLM manifest + labels.")
    p.add_argument("--crops-root", type=Path, required=True)
    p.add_argument("--gt", type=Path, required=True)
    p.add_argument("--recipe-map", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--conditions",
        default="fixed",
        help="Comma-separated capture conditions to include, e.g. fixed or fixed,noisy.",
    )
    p.add_argument("--condition", default=None, help="Deprecated alias for --conditions.")
    p.add_argument(
        "--subsets",
        default="uniform_leftover",
        help="Comma-separated subsets to include, e.g. uniform_leftover,ingredient_only,ingredient_removed.",
    )
    p.add_argument("--subset", default=None, help="Deprecated alias for --subsets.")
    p.add_argument("--levels", default="100,075,050,025")
    p.add_argument("--priors", default="no_prior,menu_only")
    p.add_argument("--volume-table", type=Path, default=None)
    p.add_argument(
        "--missing-volume",
        choices=("error", "skip"),
        default="error",
        help="Behavior when a requested volume prior has no (recipe,leftover) entry.",
    )
    p.add_argument("--manifest-name", default="manifest.jsonl")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    levels = tuple(x.strip() for x in args.levels.split(",") if x.strip())
    condition_arg = args.condition if args.condition is not None else args.conditions
    conditions = tuple(x.strip() for x in condition_arg.split(",") if x.strip())
    subset_arg = args.subset if args.subset is not None else args.subsets
    subsets = tuple(x.strip() for x in subset_arg.split(",") if x.strip())
    priors = tuple(x.strip() for x in args.priors.split(",") if x.strip())
    unknown = [x for x in priors if x not in PRIORS]
    if unknown:
        raise SystemExit(f"unknown priors: {unknown}; allowed={PRIORS}")

    samples = load_mllm_samples(
        args.crops_root,
        args.gt,
        conditions=conditions,
        subsets=subsets,
        levels=levels,
        manifest_name=args.manifest_name,
    )
    menu_map = load_menu_map(args.recipe_map)
    volume_map = load_volume_table(args.volume_table)

    manifest_rows: list[dict] = []
    label_rows: list[dict] = []
    skipped_volume = 0

    for s in samples:
        label_rows.append(
            {
                "sample_id": s.sample_id,
                "recipe_id": s.recipe_id,
                "plate_id": s.plate_id,
                "subset": s.subset,
                "leftover": s.leftover,
                "ingredient_state": s.ingredient_state,
                "condition": s.condition,
                "gt_sample_id": s.gt_sample_id,
                "gt_mass_g": s.gt_mass_g,
                "gt_kcal": s.gt_kcal,
            }
        )
        menu = menu_map.get(s.recipe_id)
        volume = volume_map.get(volume_lookup_key(s.recipe_id, s.subset, s.leftover, s.ingredient_state))
        for prior in priors:
            wants_volume = prior in ("volume_only", "menu_volume")
            if wants_volume and volume is None:
                if args.missing_volume == "skip":
                    skipped_volume += 1
                    continue
                raise SystemExit(
                    f"missing volume for {s.recipe_id}/{s.subset}/{s.leftover}/{s.ingredient_state}; "
                    "provide --volume-table or use --missing-volume skip"
                )
            manifest_rows.append(
                {
                    "sample_id": s.sample_id,
                    "prior": prior,
                    "image_path": str(s.image_path),
                    "prompt": build_prompt(prior=prior, menu=menu, volume=volume),
                }
            )

    n_manifest = write_jsonl(args.out_dir / "inference_manifest.jsonl", manifest_rows)
    n_labels = write_jsonl(args.out_dir / "labels.jsonl", label_rows)
    summary = {
        "n_samples": len(samples),
        "n_manifest_rows": n_manifest,
        "n_label_rows": n_labels,
        "priors": list(priors),
        "levels": list(levels),
        "conditions": list(conditions),
        "subsets": list(subsets),
        "volume_rows_skipped": skipped_volume,
        "gt_leakage_guard": "inference_manifest excludes gt_mass_g and gt_kcal",
    }
    write_jsonl(args.out_dir / "manifest_summary.jsonl", [summary])
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

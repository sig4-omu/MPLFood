"""Zero-shot MLLM estimation stability and auxiliary accuracy metrics.

Main metrics:
* CV_mass / CV_kcal per (model_id, prior, recipe_id, leftover), across plates.
* Mean CV_mass / Mean CV_kcal per (model_id, prior), averaged over valid cells.

Auxiliary metrics:
* PMAE_mass / PMAE_kcal per (model_id, prior), over joined predictions.

Missing/invalid handling is explicit in the output: cells with fewer than
``--min-plates`` parseable plates, or near-zero means, are marked invalid and
excluded from Mean CV.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from common import read_jsonl, write_jsonl


def _std(values: list[float], ddof: int) -> float:
    n = len(values)
    if n == 0 or n <= ddof:
        return float("nan")
    mu = fmean(values)
    return math.sqrt(sum((x - mu) ** 2 for x in values) / (n - ddof))


def _cv(values: list[float], *, ddof: int, eps: float) -> tuple[float | None, float, float]:
    mu = fmean(values)
    if abs(mu) <= eps:
        return None, mu, float("nan")
    sd = _std(values, ddof)
    return sd / mu, mu, sd


def _pmae(y_true: list[float], y_pred: list[float], *, eps: float) -> dict:
    if not y_true:
        return {"pmae": None, "mae": None, "gt_mean": None, "n": 0}
    mae = fmean(abs(p - t) for p, t in zip(y_pred, y_true))
    gt_mean = fmean(y_true)
    pmae = None if abs(gt_mean) <= eps else mae / gt_mean
    return {"pmae": pmae, "mae": mae, "gt_mean": gt_mean, "n": len(y_true)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute MLLM CV/PMAE metrics.")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--min-plates", type=int, default=2, help="Deprecated alias for --min-units.")
    p.add_argument("--min-units", type=int, default=None)
    p.add_argument(
        "--consistency-axis",
        choices=("plate", "capture"),
        default="plate",
        help="plate = CV across distinct plates; capture = CV across repeated captures of the same plate.",
    )
    p.add_argument("--epsilon", type=float, default=1e-8)
    p.add_argument(
        "--std-ddof",
        type=int,
        default=0,
        help="0 = population std over plates; 1 = sample std.",
    )
    p.add_argument(
        "--filter-condition",
        default=None,
        help="If set, keep only joined rows with this condition (e.g. 'fixed'). "
        "Applied to BOTH CV and PMAE so they cover the same evaluation samples. "
        "Default None = no filter (existing behavior unchanged).",
    )
    p.add_argument(
        "--filter-subset",
        default=None,
        help="If set, keep only joined rows with this subset (e.g. 'uniform_leftover'). "
        "Applied to BOTH CV and PMAE. Default None = no filter.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    labels = {row["sample_id"]: row for row in read_jsonl(args.labels)}
    preds = [row for row in read_jsonl(args.predictions) if row.get("parse_ok", True)]

    joined = []
    missing_labels = 0
    for p in preds:
        lab = labels.get(p.get("sample_id"))
        if lab is None:
            missing_labels += 1
            continue
        mass = p.get("estimated_mass_g")
        kcal = p.get("estimated_kcal")
        if mass is None or kcal is None:
            continue
        joined.append(
            {
                "sample_id": p["sample_id"],
                "model_id": str(p.get("model_id") or "UNKNOWN_MODEL"),
                "prior": str(p.get("prior") or "UNKNOWN_PRIOR"),
                "recipe_id": lab["recipe_id"],
                "subset": str(lab.get("subset") or "uniform_leftover"),
                "leftover": str(lab["leftover"]),
                "ingredient_state": str(lab.get("ingredient_state") or ""),
                "condition": str(lab.get("condition") or "UNKNOWN_CONDITION"),
                "plate_id": lab["plate_id"],
                "estimated_mass_g": float(mass),
                "estimated_kcal": float(kcal),
                "gt_mass_g": float(lab["gt_mass_g"]),
                "gt_kcal": float(lab["gt_kcal"]),
            }
        )

    # Optional condition/subset filter, applied to the joined rows BEFORE both
    # the CV cells and the PMAE pred_rows are derived from them, so the two
    # metrics are computed on exactly the same evaluation samples. With no
    # filter set, `joined` is untouched and downstream output is identical to
    # the previous behavior.
    n_joined_before_filter = len(joined)
    excluded_by_condition_subset: dict[str, int] = defaultdict(int)
    if args.filter_condition is not None or args.filter_subset is not None:
        kept = []
        for row in joined:
            keep = (
                (args.filter_condition is None or row["condition"] == args.filter_condition)
                and (args.filter_subset is None or row["subset"] == args.filter_subset)
            )
            if keep:
                kept.append(row)
            else:
                excluded_by_condition_subset[f'{row["condition"]}/{row["subset"]}'] += 1
        joined = kept

    min_units = args.min_units if args.min_units is not None else args.min_plates
    cells: dict[tuple[str, str, str, str, str, str, str, str], list[dict]] = defaultdict(list)
    for row in joined:
        plate_cell = row["plate_id"] if args.consistency_axis == "capture" else ""
        key = (
            row["model_id"],
            row["prior"],
            row["condition"],
            row["recipe_id"],
            row["subset"],
            row["leftover"],
            row["ingredient_state"],
            plate_cell,
        )
        cells[key].append(row)

    cell_rows = []
    for (model_id, prior, condition, recipe_id, subset, leftover, ingredient_state, plate_cell), rows in sorted(cells.items()):
        unit_groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            unit_key = r["plate_id"] if args.consistency_axis == "plate" else r["sample_id"]
            unit_groups[unit_key].append(r)
        mass_values = [fmean([r["estimated_mass_g"] for r in rs]) for rs in unit_groups.values()]
        kcal_values = [fmean([r["estimated_kcal"] for r in rs]) for rs in unit_groups.values()]
        valid = len(unit_groups) >= min_units
        reason = None
        if not valid:
            reason = f"n_units<{min_units}"
            cv_mass = cv_kcal = None
            mean_mass = mean_kcal = sd_mass = sd_kcal = None
        else:
            cv_mass, mean_mass, sd_mass = _cv(mass_values, ddof=args.std_ddof, eps=args.epsilon)
            cv_kcal, mean_kcal, sd_kcal = _cv(kcal_values, ddof=args.std_ddof, eps=args.epsilon)
            if cv_mass is None or cv_kcal is None:
                valid = False
                reason = "near_zero_mean"
        cell = {
            "model_id": model_id,
            "prior": prior,
            "condition": condition,
            "consistency_axis": args.consistency_axis,
            "recipe_id": recipe_id,
            "subset": subset,
            "leftover": leftover,
            "ingredient_state": ingredient_state,
            "n_rows": len(rows),
            "n_units": len(unit_groups),
            "n_plates": len({r["plate_id"] for r in rows}),
            "n_captures": len({r["sample_id"] for r in rows}),
            "plate_ids": sorted({r["plate_id"] for r in rows}),
            "unit_ids": sorted(unit_groups),
            "valid_cv": valid,
            "invalid_reason": reason,
            "CV_mass": cv_mass,
            "CV_kcal": cv_kcal,
            "mean_estimated_mass_g": mean_mass,
            "std_estimated_mass_g": sd_mass,
            "mean_estimated_kcal": mean_kcal,
            "std_estimated_kcal": sd_kcal,
        }
        if args.consistency_axis == "capture":
            cell["plate_id"] = plate_cell
        cell_rows.append(cell)

    by_model_prior: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in cell_rows:
        by_model_prior[(row["model_id"], row["prior"], row["condition"])].append(row)

    summary_rows = []
    for (model_id, prior, condition), rows in sorted(by_model_prior.items()):
        valid_rows = [r for r in rows if r["valid_cv"]]
        pred_rows = [
            r for r in joined
            if r["model_id"] == model_id and r["prior"] == prior and r["condition"] == condition
        ]
        mass_aux = _pmae(
            [r["gt_mass_g"] for r in pred_rows],
            [r["estimated_mass_g"] for r in pred_rows],
            eps=args.epsilon,
        )
        kcal_aux = _pmae(
            [r["gt_kcal"] for r in pred_rows],
            [r["estimated_kcal"] for r in pred_rows],
            eps=args.epsilon,
        )
        summary_rows.append(
            {
                "model_id": model_id,
                "prior": prior,
                "condition": condition,
                "consistency_axis": args.consistency_axis,
                "n_prediction_rows": len(pred_rows),
                "n_cells": len(rows),
                "n_valid_cv_cells": len(valid_rows),
                "Mean_CV_mass": fmean([r["CV_mass"] for r in valid_rows]) if valid_rows else None,
                "Mean_CV_kcal": fmean([r["CV_kcal"] for r in valid_rows]) if valid_rows else None,
                "PMAE_mass": mass_aux["pmae"],
                "PMAE_kcal": kcal_aux["pmae"],
                "MAE_mass_g": mass_aux["mae"],
                "MAE_kcal": kcal_aux["mae"],
                "gt_mean_mass_g": mass_aux["gt_mean"],
                "gt_mean_kcal": kcal_aux["gt_mean"],
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "metrics_by_cell.jsonl", cell_rows)
    write_jsonl(args.out_dir / "metrics_summary.jsonl", summary_rows)
    meta = {
        "n_predictions_input": len(preds),
        "n_predictions_joined": len(joined),
        "missing_labels": missing_labels,
        "min_units": min_units,
        "min_plates_alias": args.min_plates,
        "consistency_axis": args.consistency_axis,
        "epsilon": args.epsilon,
        "std_ddof": args.std_ddof,
        "filter_condition": args.filter_condition,
        "filter_subset": args.filter_subset,
        "n_joined_before_filter": n_joined_before_filter,
        "n_joined_after_filter": len(joined),
        "excluded_by_condition_subset": dict(sorted(excluded_by_condition_subset.items())),
    }
    (args.out_dir / "metrics_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    )
    print(meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

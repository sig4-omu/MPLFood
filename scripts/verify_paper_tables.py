#!/usr/bin/env python3
"""Recompute the result tables of the MPLFood paper (ACM MM Asia 2026) from `results/`.

Read-only and standard-library only; needs no GPU and no dataset:

    python3 scripts/verify_paper_tables.py

Main paper: Table 3 (zero-shot MLLMs), Table 4 (supervised nutrition
estimation), Table 5 (supervised leftover-rate estimation).
Supplementary: Table 3/4 (scalar volume proxy), Table 5 (macronutrients),
Tables 6/7 (leave-one-plate-out).

Labels: configs/nutrition/camera_ready/. Results: results/.

Conventions: std over folds is the population std; CV uses the population
std of the six plate-wise values divided by their mean.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
# Table 3 labels; handheld rows carry the label of their fixed-camera capture.
LABELS = ROOT / "configs/nutrition/camera_ready/labels_by_capture.jsonl"
# Supervised results (Table 4, supp. Tables 5-7) and the leave-one-plate-out predictions.
NUTRITION_RES = RES / "nutrition_estimation"
LOPO_RES = RES / "supplementary" / "lopo_swin"

TARGETS = (
    "remaining_mass_g",
    "remaining_calories_kcal",
    "remaining_fat_g",
    "remaining_carbohydrate_g",
    "remaining_protein_g",
)

# Table 4 rows: (model, input, experiment id)
NUTRITION = [
    ("InceptionV3", "RGB", "inceptionv3_rgb"),
    ("ResNet-50", "RGB", "resnet50_rgb"),
    ("ConvNeXt-T", "RGB", "convnext_t_rgb"),
    ("Swin-T", "RGB", "swin_t_rgb"),
    ("Nutrition5k early fusion", "RGB-D", "nutrition5k_rgbd"),
    ("ResNet fusion", "RGB-D", "resnet50_rgbd_fusion"),
    ("Swin-T fusion", "RGB-D", "swin_t_rgbd_fusion"),
    ("OmniFood8K adaptation", "RGB+Pred.D", "omnifood8k_pseudo_depth"),
    ("ResNet V+ fusion", "RGB+V+", "resnet50_mv_fusion"),
    ("Swin-T V+ fusion", "RGB+V+", "swin_t_mv_fusion"),
]

# Table 5 rows: (backbone, reference condition, experiment id)
LEFTOVER = [
    ("ResNet-50", "Same-plate", "resnet50_same_plate"),
    ("ResNet-50", "30% cross-plate", "resnet50_cross_plate30"),
    ("Swin-T", "Same-plate", "swin_t_same_plate"),
    ("Swin-T", "30% cross-plate", "swin_t_cross_plate30"),
]

# Table 3: (display name, results directory)
MLLM = [("Qwen", "qwen27b"), ("InternVL", "internvl38b"), ("Gemma", "gemma31b")]
PRIORS = [
    ("RGB", "no_prior"),
    ("+Menu", "menu_only"),
    ("+V", "volume_only"),
    ("+Menu+V", "menu_volume"),
]

PLATES = ["a", "b", "c", "d", "f", "g"]
PNAME = dict(zip(PLATES, ["P1", "P2", "P3", "P4", "P5", "P6"]))

_FIXED = re.compile(r"^(?P<rec>.+)_plate_(?P<plate>[a-g])_uniform_(?P<lvl>\d{3})_fixed$")


def load_jsonl(path: Path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def mean_std(values, scale=100.0, digits=1):
    return f"{scale * statistics.fmean(values):.{digits}f}±{scale * statistics.pstdev(values):.{digits}f}"


def mean_cv(groups):
    """Mean over groups of pstdev/mean of the per-plate values."""
    cvs = []
    for values in groups:
        m = statistics.fmean(values)
        if len(values) >= 2 and m:
            cvs.append(statistics.pstdev(values) / m)
    return statistics.fmean(cvs), len(cvs)


def table3(labels_path: Path = LABELS) -> None:
    """CV columns read metrics_summary.jsonl (they do not depend on labels); PMAE columns are pooled over labels_path."""
    print(f"Table 3: zero-shot MLLMs — CV over 100 image sets, pooled PMAE (%)  [labels: {labels_path.relative_to(ROOT)}]")
    print(f"{'Model':9s} {'Cue':9s} {'CV mass':>8s} {'CV kcal':>8s} {'Fix mass':>9s} {'Fix kcal':>9s} {'Brd mass':>9s} {'Brd kcal':>9s}")
    labels = {row["sample_id"]: row for row in load_jsonl(labels_path)}
    for name, model in MLLM:
        d = RES / "mllm_zero_shot" / model
        summaries = {r["prior"]: r for r in load_jsonl(d / "metrics_plate_uniform_fixed/metrics_summary.jsonl")}
        current = {(r["sample_id"], r["prior"]): r for r in load_jsonl(d / "predictions.jsonl") if r.get("parse_ok")}
        # Ingredient-removal rows use the run whose prompts omit seasoning names.
        without_seasonings = {
            (r["sample_id"], r["prior"]): r
            for r in load_jsonl(d / "predictions_menu_without_seasonings.jsonl")
            if r.get("parse_ok")
        }
        for label, prior in PRIORS:
            joined, fixed = [], []
            for sid, lab in labels.items():
                if lab["subset"] == "uniform_leftover" and lab["condition"] == "fixed":
                    p = current[(sid, prior)]
                    fixed.append((float(lab["gt_mass_g"]), float(p["estimated_mass_g"]),
                                  float(lab["gt_kcal"]), float(p["estimated_kcal"])))
                if lab["subset"] == "uniform_leftover" and lab["condition"] in ("fixed", "noisy"):
                    p = current[(sid, prior)]
                elif lab["subset"] == "ingredient_removed":
                    p = without_seasonings[(sid, prior)]
                else:
                    continue
                joined.append((float(lab["gt_mass_g"]), float(p["estimated_mass_g"]),
                               float(lab["gt_kcal"]), float(p["estimated_kcal"])))
            if len(joined) != 1259 or len(fixed) != 600:
                sys.exit(f"{model}/{prior}: expected 1259 broad-set and 600 fixed rows, found {len(joined)}, {len(fixed)}")

            def pooled(rows):
                return (100 * sum(abs(pm - gm) for gm, pm, _, _ in rows) / sum(gm for gm, _, _, _ in rows),
                        100 * sum(abs(pk - gk) for _, _, gk, pk in rows) / sum(gk for _, _, gk, _ in rows))
            f_mass, f_kcal = pooled(fixed)
            b_mass, b_kcal = pooled(joined)
            s = summaries[prior]
            print(f"{name:9s} {label:9s} {s['Mean_CV_mass']:8.3f} {s['Mean_CV_kcal']:8.3f} "
                  f"{f_mass:9.1f} {f_kcal:9.1f} {b_mass:9.1f} {b_kcal:9.1f}")


def nutrition_rows(exp):
    rows = defaultdict(list)
    with (NUTRITION_RES / exp / "predictions.csv").open() as handle:
        for row in csv.DictReader(handle):
            rows[row["fold"]].append(row)
    return rows


def table4() -> None:
    print("\nTable 4: supervised nutrition estimation — CV (100 image sets), PMAE (%) fold mean±std")
    print(f"{'Model':25s} {'Input':11s} {'CV mass':>8s} {'CV kcal':>8s} {'Fix mass':>10s} {'Fix kcal':>10s} {'Brd mass':>10s} {'Brd kcal':>10s}")
    for name, inp, exp in NUTRITION:
        by_fold = nutrition_rows(exp)
        if sum(len(v) for v in by_fold.values()) != 1259:
            sys.exit(f"{exp}: expected 1259 broad-set rows")
        cells = []
        for t in TARGETS[:2]:
            groups = defaultdict(list)
            for rows in by_fold.values():
                for r in rows:
                    m = _FIXED.match(r["sample_id"]) if r["condition"] == "fixed" else None
                    if m:
                        groups[(m["rec"], m["lvl"])].append(float(r["pred_" + t]))
            cv, n = mean_cv(groups.values())
            assert n == 100, (exp, n)
            cells.append(f"{cv:.3f}")
        agg = json.loads((NUTRITION_RES / exp / "metrics.json").read_text())
        pt = agg["conditions"]["fixed"]["aggregate"]["per_target"]
        for t in TARGETS[:2]:
            cells.append(f"{100 * pt[t]['pmae_mean']:.1f}±{100 * pt[t]['pmae_std']:.1f}")
        for t in TARGETS[:2]:
            per_fold = []
            for rows in by_fold.values():
                err = sum(abs(float(r["pred_" + t]) - float(r["gt_" + t])) for r in rows)
                per_fold.append(err / sum(float(r["gt_" + t]) for r in rows))
            cells.append(mean_std(per_fold))
        print(f"{name:25s} {inp:11s} " + " ".join(f"{c:>8s}" if i < 2 else f"{c:>10s}" for i, c in enumerate(cells)))


def table5() -> None:
    print("\nTable 5: supervised leftover-rate estimation (same-plate fixed-camera test pairs)")
    print(f"{'Backbone':10s} {'Reference':16s} {'Mass CV':>8s} {'Total MAE(%)':>13s} {'Ing. MAE(%)':>12s}  sets")
    for backbone, ref, exp in LEFTOVER:
        d = RES / "leftover_estimation" / exp
        agg = json.loads((d / "metrics.json").read_text())["settings"]["fixed"]["aggregate"]
        groups = defaultdict(dict)
        with (d / "predictions.csv").open() as handle:
            for r in csv.DictReader(handle):
                m = _FIXED.match(r["post_sample_id"])
                groups[(m["rec"], m["lvl"])][m["plate"]] = (float(r["pred_total"]), float(r["gt_total"]))
        # Identical-food groups: >=3 plates with GT leftover rates within 0.01.
        # CV of the predicted rate equals CV of predicted remaining mass, because
        # the GT full-serving mass is shared by all plates of the group.
        valid = [[p for p, _ in g.values()] for g in groups.values()
                 if len(g) >= 3 and max(t for _, t in g.values()) - min(t for _, t in g.values()) <= 0.01]
        cv, n = mean_cv(valid)
        total = f"{100 * agg['overall']['mae']['mean']:.1f}±{100 * agg['overall']['mae']['std']:.1f}"
        ing = f"{100 * agg['ingredient']['mae']['mean']:.1f}±{100 * agg['ingredient']['mae']['std']:.1f}"
        print(f"{backbone:10s} {ref:16s} {cv:8.3f} {total:>13s} {ing:>12s}  n={n}")


def supp_tables_3_4() -> None:
    d = RES / "supplementary/vp_scalar_stats"
    print("\nSupp. Table 3: mean CV of the six plate-wise scalar volume proxies, by portion level")
    sets = list(csv.DictReader((d / "1_set_cv.csv").open()))
    by_level = defaultdict(list)
    for r in sets:
        by_level[r["portion_level"]].append(float(r["cv"]))
    allv = [float(r["cv"]) for r in sets]
    print("  " + "  ".join(f"{lvl}%: {statistics.fmean(by_level[lvl]):.3f}" for lvl in ("100", "075", "050", "025"))
          + f"  All: {statistics.fmean(allv):.3f}")
    print(f"  (all sets: median {statistics.median(allv):.3f}, sd {statistics.stdev(allv):.3f}, "
          f"min {min(allv):.3f}, max {max(allv):.3f}, n={len(allv)})")
    print("Supp. Table 4: mean relative plate-wise value v_p / V+")
    bias = list(csv.DictReader((d / "3_plate_bias.csv").open()))
    print("  " + "  ".join(f"{r['plate']}: {float(r['r_mean']):.3f}" for r in bias))


def supp_table_5() -> None:
    print("\nSupp. Table 5: macronutrient PMAE (%) on the fixed-camera subset, fold mean±std")
    print(f"{'Model':25s} {'Fat':>10s} {'Carb.':>10s} {'Protein':>10s}")
    for name, _, exp in NUTRITION:
        pt = json.loads((NUTRITION_RES / exp / "metrics.json").read_text())["conditions"]["fixed"]["aggregate"]["per_target"]
        cells = [f"{100 * pt[t]['pmae_mean']:.1f}±{100 * pt[t]['pmae_std']:.1f}" for t in TARGETS[2:]]
        print(f"{name:25s} " + " ".join(f"{c:>10s}" for c in cells))


def supp_tables_6_7() -> None:
    rows = load_jsonl(LOPO_RES / "lopo_predictions.jsonl")
    cells = defaultdict(list)
    for r in rows:
        cells[(r["cond"], r["held_out_plate"], r["fold"])].append(r)

    def pmae(rr, k):
        return 100 * sum(abs(r[f"pred_{k}"] - r[f"gt_{k}"]) for r in rr) / sum(r[f"gt_{k}"] for r in rr)

    names = {"rgb_swin": "Swin-T RGB", "mv_swin": "Swin-T V+ fusion"}
    print("\nSupp. Table 6: leave-one-plate-out (PMAE fold mean±std; CV5 = trained plates, CV6 = all six)")
    avg = {}
    for cond, label in names.items():
        per_plate = []
        for hop in PLATES:
            folds = []
            for f in range(5):
                rr = cells[(cond, hop, f)]
                held = [r for r in rr if r["plate"] == hop]
                sets = defaultdict(dict)
                for r in rr:
                    sets[(r["recipe"], r["level"])][r["plate"]] = r["pred_mass"]
                cv6, _ = mean_cv([list(s.values()) for s in sets.values()])
                cv5, _ = mean_cv([[v for p, v in s.items() if p != hop] for s in sets.values()])
                folds.append((pmae(held, "mass"), pmae(held, "kcal"), cv5, cv6))
            pm = [x[0] for x in folds]; pk = [x[1] for x in folds]
            c5 = statistics.fmean(x[2] for x in folds); c6 = statistics.fmean(x[3] for x in folds)
            per_plate.append((statistics.fmean(pm), statistics.fmean(pk), c5, c6))
            print(f"  {label:17s} {PNAME[hop]}  mass {mean_std(pm, 1)}  kcal {mean_std(pk, 1)}  CV5 {c5:.3f}  CV6 {c6:.3f}")
        a = [statistics.fmean(x[i] for x in per_plate) for i in range(4)]
        avg[cond] = a
        print(f"  {label:17s} Avg mass {a[0]:.1f}  kcal {a[1]:.1f}  CV5 {a[2]:.3f}  CV6 {a[3]:.3f}")
    print("Supp. Table 7: dish-level CV vs LOPO (Mass PMAE, kcal PMAE, Mass CV)")
    for cond, exp in (("rgb_swin", "swin_t_rgb"), ("mv_swin", "swin_t_mv_fusion")):
        pt = json.loads((NUTRITION_RES / exp / "metrics.json").read_text())["conditions"]["fixed"]["aggregate"]["per_target"]
        groups = defaultdict(list)
        for rows in nutrition_rows(exp).values():
            for r in rows:
                m = _FIXED.match(r["sample_id"]) if r["condition"] == "fixed" else None
                if m:
                    groups[(m["rec"], m["lvl"])].append(float(r["pred_remaining_mass_g"]))
        cv, _ = mean_cv(groups.values())
        print(f"  {names[cond]:17s} Dish-level {100 * pt[TARGETS[0]]['pmae_mean']:.1f}  "
              f"{100 * pt[TARGETS[1]]['pmae_mean']:.1f}  {cv:.3f}")
        print(f"  {names[cond]:17s} LOPO       {avg[cond][0]:.1f}  {avg[cond][1]:.1f}  {avg[cond][3]:.3f}")


if __name__ == "__main__":
    table3()
    table4()
    table5()
    supp_tables_3_4()
    supp_table_5()
    supp_tables_6_7()

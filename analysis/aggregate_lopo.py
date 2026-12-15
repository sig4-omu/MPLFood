#!/usr/bin/env python3
"""Aggregate LOPO predictions into supplementary Tables S1-S5 (markdown)."""
import json, statistics, collections
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "outputs/lopo_swin"
PRED = RES / "lopo_predictions.jsonl"
LEAK = RES / "leak_report.json"
OUT = RES / "TABLES.md"

PLATES = ["a", "b", "c", "d", "f", "g"]
PNAME = {"a": "P1", "b": "P2", "c": "P3", "d": "P4", "f": "P5", "g": "P6"}
WIDTH = {"a": 125, "b": 172, "c": 208, "d": 267, "f": 150, "g": 200}
HEIGHT = {"a": 61, "b": 47, "c": 50, "d": 32, "f": 23, "g": 18}
TYPE = {"a": "bowl", "b": "bowl", "c": "bowl", "d": "shallow plate",
        "f": "shallow plate", "g": "shallow plate"}
COND = {"rgb_swin": "Swin-T RGB", "mv_swin": "Swin-T M_V fusion"}


def pmae(rows, k):
    num = sum(abs(r[f"pred_{k}"] - r[f"gt_{k}"]) for r in rows)
    den = sum(r[f"gt_{k}"] for r in rows)
    return 100 * num / den if den else float("nan")


def seen_baseline():
    """fixed per-target PMAE (fold mean±std) for Swin-T RGB (swin_t_rgb) & M_V (swin_t_mv_fusion)."""
    out = {}
    for cond, exp in [("rgb_swin", "swin_t_rgb"), ("mv_swin", "swin_t_mv_fusion")]:
        pt = json.load((ROOT / f"outputs/{exp}/eval/metrics.json").open())
        pt = pt["conditions"]["fixed"]["aggregate"]["per_target"]
        out[cond] = {"mass": (100 * pt["remaining_mass_g"]["pmae_mean"], 100 * pt["remaining_mass_g"]["pmae_std"]),
                     "kcal": (100 * pt["remaining_calories_kcal"]["pmae_mean"], 100 * pt["remaining_calories_kcal"]["pmae_std"])}
    return out


def main():
    rows = [json.loads(l) for l in PRED.open()]
    # index by cell
    cell = collections.defaultdict(list)
    for r in rows:
        cell[(r["cond"], r["held_out_plate"], r["fold"])].append(r)

    # per-cell metrics
    per_cell = {}
    for key, rr in cell.items():
        cond, hop, fold = key
        hop_rows = [r for r in rr if r["plate"] == hop]
        pm = pmae(hop_rows, "mass"); pk = pmae(hop_rows, "kcal")
        # CV per (recipe, level) image set
        sets = collections.defaultdict(dict)  # (recipe,level) -> plate -> pred_mass
        for r in rr:
            sets[(r["recipe"], r["level"])][r["plate"]] = r["pred_mass"]
        cva, cvb = [], []
        for pl in sets.values():
            six = list(pl.values())
            five = [v for p, v in pl.items() if p != hop]
            if len(six) >= 2 and statistics.fmean(six):
                cva.append(statistics.pstdev(six) / statistics.fmean(six))
            if len(five) >= 2 and statistics.fmean(five):
                cvb.append(statistics.pstdev(five) / statistics.fmean(five))
        per_cell[key] = {"pmae_mass": pm, "pmae_kcal": pk,
                         "cv_a": statistics.fmean(cva), "cv_b": statistics.fmean(cvb)}

    # per (cond, plate): mean/std over folds
    per_cp = {}
    for cond in COND:
        for hop in PLATES:
            vals = [per_cell[(cond, hop, f)] for f in range(5)]
            per_cp[(cond, hop)] = {
                "mass_m": statistics.fmean(v["pmae_mass"] for v in vals),
                "mass_s": statistics.pstdev(v["pmae_mass"] for v in vals),
                "kcal_m": statistics.fmean(v["pmae_kcal"] for v in vals),
                "kcal_s": statistics.pstdev(v["pmae_kcal"] for v in vals),
                "cv_a": statistics.fmean(v["cv_a"] for v in vals),
                "cv_b": statistics.fmean(v["cv_b"] for v in vals)}

    seen = seen_baseline()
    lopo_avg = {c: {"mass": statistics.fmean(per_cp[(c, p)]["mass_m"] for p in PLATES),
                    "kcal": statistics.fmean(per_cp[(c, p)]["kcal_m"] for p in PLATES),
                    "cv": statistics.fmean(per_cp[(c, p)]["cv_a"] for p in PLATES)}
                for c in COND}

    L = []
    # ---- Table S1 ----
    L += ["## Table S1: LOPO main results", "",
          "| Model | Held-out plate | Mass PMAE (%) | kcal PMAE (%) | Mass CV (a) | Mass CV (b) |",
          "|---|---|---|---|---|---|"]
    for cond in COND:
        for hop in PLATES:
            d = per_cp[(cond, hop)]
            L.append(f"| {COND[cond]} | {PNAME[hop]} ({WIDTH[hop]} mm) | "
                     f"{d['mass_m']:.1f} ± {d['mass_s']:.1f} | {d['kcal_m']:.1f} ± {d['kcal_s']:.1f} | "
                     f"{d['cv_a']:.3f} | {d['cv_b']:.3f} |")
        a = lopo_avg[cond]
        cva = statistics.fmean(per_cp[(cond, p)]["cv_a"] for p in PLATES)
        cvb = statistics.fmean(per_cp[(cond, p)]["cv_b"] for p in PLATES)
        mm = statistics.fmean(per_cp[(cond, p)]["mass_m"] for p in PLATES)
        ms = statistics.pstdev(per_cp[(cond, p)]["mass_m"] for p in PLATES)
        km = statistics.fmean(per_cp[(cond, p)]["kcal_m"] for p in PLATES)
        ks = statistics.pstdev(per_cp[(cond, p)]["kcal_m"] for p in PLATES)
        L.append(f"| **{COND[cond]} (avg)** | **6-plate mean** | **{mm:.1f} ± {ms:.1f}** | "
                 f"**{km:.1f} ± {ks:.1f}** | **{cva:.3f}** | **{cvb:.3f}** |")
    L.append("")

    # ---- Table S2 ----
    L += ["## Table S2: seen-plate vs LOPO", "",
          "| Model | Protocol | Mass PMAE (%) | kcal PMAE (%) | Mass CV | ΔMass PMAE |",
          "|---|---|---|---|---|---|"]
    for cond in COND:
        sm = seen[cond]["mass"][0]; lm = lopo_avg[cond]["mass"]
        dabs = lm - sm; drel = 100 * dabs / sm
        L.append(f"| {COND[cond]} | seen-plate (Table 4) | {seen[cond]['mass'][0]:.1f} ± {seen[cond]['mass'][1]:.1f} "
                 f"| {seen[cond]['kcal'][0]:.1f} ± {seen[cond]['kcal'][1]:.1f} | — | — |")
        L.append(f"| {COND[cond]} | LOPO (avg) | {lm:.1f} | {lopo_avg[cond]['kcal']:.1f} "
                 f"| {lopo_avg[cond]['cv']:.3f} | +{dabs:.1f} pt (+{drel:.0f}%) |")
    L.append("")

    # ---- Table S3 ----
    L += ["## Table S3: plate shape vs degradation", "",
          "| Plate | Dimensions (mm) | Height (mm) | RGB ΔPMAE | M_V ΔPMAE | 差 (RGB−M_V LOPO) |",
          "|---|---|---|---|---|---|"]
    d_rgb, d_mv, diff, widths, areas = [], [], [], [], []
    for hop in PLATES:
        rgb_l = per_cp[("rgb_swin", hop)]["mass_m"]; mv_l = per_cp[("mv_swin", hop)]["mass_m"]
        drgb = rgb_l - seen["rgb_swin"]["mass"][0]; dmv = mv_l - seen["mv_swin"]["mass"][0]
        gap = rgb_l - mv_l
        d_rgb.append(drgb); d_mv.append(dmv); diff.append(gap)
        widths.append(WIDTH[hop]); areas.append(3.14159 * (WIDTH[hop] / 2) ** 2 / 100)
        L.append(f"| {PNAME[hop]} | {WIDTH[hop]} ({TYPE[hop]}) | {HEIGHT[hop]} | "
                 f"{drgb:+.1f} | {dmv:+.1f} | {gap:+.1f} |")
    r_w_rgb = np.corrcoef(widths, d_rgb)[0, 1]
    r_w_mv = np.corrcoef(widths, d_mv)[0, 1]
    r_a_rgb = np.corrcoef(areas, d_rgb)[0, 1]
    r_a_mv = np.corrcoef(areas, d_mv)[0, 1]
    L += ["", f"- corr(width, RGB ΔPMAE) = {r_w_rgb:.2f}; corr(width, M_V ΔPMAE) = {r_w_mv:.2f}",
          f"- corr(open-area, RGB ΔPMAE) = {r_a_rgb:.2f}; corr(open-area, M_V ΔPMAE) = {r_a_mv:.2f}", ""]

    # ---- Table S4 ----
    L += ["## Table S4: per-fold raw values", "",
          "| Model | Held-out plate | Fold | Mass PMAE | kcal PMAE |",
          "|---|---|---|---|---|"]
    for cond in COND:
        for hop in PLATES:
            for f in range(5):
                c = per_cell[(cond, hop, f)]
                L.append(f"| {COND[cond]} | {PNAME[hop]} | {f} | {c['pmae_mass']:.1f} | {c['pmae_kcal']:.1f} |")
    L.append("")

    # ---- Table S5 (reframed leak sanity) ----
    leak = json.load(LEAK.open())
    by_plate = collections.defaultdict(int)
    for c in leak["cells"]:
        by_plate[c["held_out_plate"]] += c["heldplate_in_train"]
    L += ["## Table S5: V/leak sanity check (M_V is per-image)", "",
          "M_V is computed from each plate's own depth (not a 6-plate average), so the "
          "6→5-plate V recomputation does not apply. We instead assert the held-out plate "
          "never enters training.", "",
          "| Held-out plate | held-plate captures in train (all folds/conds) | leak? |",
          "|---|---|---|"]
    for hop in PLATES:
        L.append(f"| {PNAME[hop]} | {by_plate[hop]} | {'PASS' if by_plate[hop] == 0 else 'FAIL'} |")
    L.append(f"\nall_leak_free = {leak['all_leak_free']}")

    OUT.write_text("\n".join(L))
    print("\n".join(L))
    print("\nsaved:", OUT)


if __name__ == "__main__":
    main()

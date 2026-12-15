#!/usr/bin/env python3
"""Aggregate the per-plate scalar volume proxy v_p over the 100 plate-variation
image sets (25 dishes x 4 portion levels x 6 plates). Outputs CSVs + PDF figures.

Input: the volume index of build_volume.py (v_p = V_cm3 per capture), uniform_leftover / fixed.
CV uses population std (std/mean, ddof=0) to match build_volume_prior.volume_cv.
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INDEX = Path("/data/crops/_volume_maps/index.csv")
OUT = Path("outputs/vp_scalar_stats")
OUT.mkdir(parents=True, exist_ok=True)
PMAP = {"a": "P1", "b": "P2", "c": "P3", "d": "P4", "f": "P5", "g": "P6"}
PORDER = ["P1", "P2", "P3", "P4", "P5", "P6"]
LORDER = ["100", "075", "050", "025"]
R3 = lambda x: round(float(x), 3)
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})


def load():
    rows, dropped = [], 0
    for r in csv.DictReader(INDEX.open()):
        sid = r["sample_id"]
        if "_uniform_" not in sid or not sid.endswith("_fixed"):
            continue
        try:
            vp = float(r["V_cm3"])
        except (TypeError, ValueError):
            vp = 0.0
        if not vp or vp <= 0:
            dropped += 1
            continue
        rows.append({"dish": r["recipe_id"], "level": r["leftover"],
                     "plate": PMAP.get(r["plate_id"], r["plate_id"]), "vp": vp})
    return rows, dropped


def write_csv(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def main():
    rows, dropped = load()
    # group into sets
    sets = {}
    for r in rows:
        sets.setdefault((r["dish"], r["level"]), {})[r["plate"]] = r["vp"]

    print(f"[input] {len(rows)} captures | dropped (missing/<=0 v_p): {dropped}")
    incomplete = [(d, l) for (d, l), p in sets.items() if len(p) != 6]
    print(f"[sets] {len(sets)} image sets | incomplete (<6 plates): {len(incomplete)}")

    # ---- 1. within-set CV + r per capture ----
    set_rows = []
    r_by_plate = {p: [] for p in PORDER}
    r_cross = {(p, l): [] for p in PORDER for l in LORDER}
    r_records = []            # (dish, level, plate, vp, V, r)
    for (dish, level), pl in sets.items():
        vals = np.array(list(pl.values()), float)
        V = vals.mean()
        cv = vals.std(ddof=0) / V if V else float("nan")
        set_rows.append([dish, level, R3(cv), R3(V), R3(vals.std(ddof=0)),
                         R3(vals.min()), R3(vals.max()), len(vals)])
        for p, vp in pl.items():
            r = vp / V if V else float("nan")
            r_by_plate[p].append(r)
            r_cross[(p, level)].append(r)
            r_records.append([dish, level, p, R3(vp), R3(V), R3(r)])

    write_csv(OUT / "1_set_cv.csv",
              ["dish_id", "portion_level", "cv", "V_mean", "v_std", "v_min", "v_max", "n_plates"],
              sorted(set_rows, key=lambda x: (x[0], LORDER.index(x[1]))))
    cvs = np.array([r[2] for r in set_rows], float)
    print(f"[1] within-set CV over {len(cvs)} sets: "
          f"mean={R3(cvs.mean())} median={R3(np.median(cvs))} std={R3(cvs.std(ddof=0))} "
          f"min={R3(cvs.min())} max={R3(cvs.max())}")

    # ---- 2. CV by portion level ----
    lvl_rows = []
    cv_by_lvl = {l: [] for l in LORDER}
    for r in set_rows:
        cv_by_lvl[r[1]].append(r[2])
    for l in LORDER:
        arr = np.array(cv_by_lvl[l], float)
        lvl_rows.append([l, R3(arr.mean()), R3(np.median(arr)), len(arr)])
        print(f"[2] level {l}: CV mean={R3(arr.mean())} median={R3(np.median(arr))} (n={len(arr)})")
    write_csv(OUT / "2_cv_by_level.csv",
              ["portion_level", "cv_mean", "cv_median", "n_sets"], lvl_rows)

    # ---- 3. per-plate systematic bias r, test vs 1 ----
    bias_rows = []
    for p in PORDER:
        arr = np.array(r_by_plate[p], float)
        t = stats.ttest_1samp(arr, 1.0)                  # two-sided: deviation from 1
        try:
            w = stats.wilcoxon(arr - 1.0)
            wstat, wp = w.statistic, w.pvalue
        except ValueError:
            wstat, wp = float("nan"), float("nan")
        bias_rows.append([p, R3(arr.mean()), R3(arr.std(ddof=0)), R3(np.median(arr)),
                          len(arr), R3(t.statistic), R3(t.pvalue), R3(wstat), R3(wp)])
        print(f"[3] {p}: r mean={R3(arr.mean())} median={R3(np.median(arr))} "
              f"t_p={R3(t.pvalue)} wilcoxon_p={R3(wp)}")
    write_csv(OUT / "3_plate_bias.csv",
              ["plate", "r_mean", "r_std", "r_median", "n", "t_stat", "t_p_two_sided",
               "wilcoxon_stat", "wilcoxon_p_two_sided"], bias_rows)

    # ---- 4. plate x level cross-tab of r mean ----
    cross_rows = []
    for p in PORDER:
        row = [p]
        for l in LORDER:
            arr = np.array(r_cross[(p, l)], float)
            row.append(R3(arr.mean()) if len(arr) else "")
        cross_rows.append(row)
    write_csv(OUT / "4_r_crosstab.csv", ["plate"] + [f"L{l}" for l in LORDER], cross_rows)

    # ---- 5. outliers ----
    top10 = sorted(set_rows, key=lambda x: -x[2])[:10]
    write_csv(OUT / "5a_top10_setcv.csv",
              ["dish_id", "portion_level", "cv", "V_mean"],
              [[r[0], r[1], r[2], r[3]] for r in top10])
    r_out = [r for r in r_records if not (0.5 <= r[5] <= 1.5)]
    write_csv(OUT / "5b_r_outliers.csv",
              ["dish_id", "portion_level", "plate", "v_p", "V", "r"],
              sorted(r_out, key=lambda x: x[5]))
    print(f"[5] top set-CV #1: {top10[0][0]} {top10[0][1]} CV={top10[0][2]} | "
          f"r outside [0.5,1.5]: {len(r_out)} captures")

    # ---- figures ----
    # Fig 1: histogram of within-set CV
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.hist(cvs, bins=20, color="0.6", edgecolor="black", linewidth=0.6)
    ax.axvline(np.median(cvs), color="black", ls="--", lw=1,
               label=f"median={np.median(cvs):.3f}")
    ax.set_xlabel("within-set CV of $v_p$ (std/mean)"); ax.set_ylabel("number of sets")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(OUT / "fig1_setcv_hist.pdf"); plt.close(fig)

    # Fig 2: boxplot CV by portion level
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    data = [cv_by_lvl[l] for l in LORDER]
    bp = ax.boxplot(data, labels=[f"{int(l)}%" for l in LORDER], patch_artist=True)
    for b in bp["boxes"]:
        b.set(facecolor="0.85", edgecolor="black")
    for med in bp["medians"]:
        med.set(color="black")
    ax.set_xlabel("portion-size level"); ax.set_ylabel("within-set CV of $v_p$")
    fig.tight_layout(); fig.savefig(OUT / "fig2_cv_by_level.pdf"); plt.close(fig)

    # Fig 3: boxplot r by plate
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    data = [r_by_plate[p] for p in PORDER]
    bp = ax.boxplot(data, labels=PORDER, patch_artist=True)
    for b in bp["boxes"]:
        b.set(facecolor="0.85", edgecolor="black")
    for med in bp["medians"]:
        med.set(color="black")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.set_xlabel("plate"); ax.set_ylabel(r"$r = v_p / V$")
    fig.tight_layout(); fig.savefig(OUT / "fig3_r_by_plate.pdf"); plt.close(fig)

    print(f"[out] CSVs + PDFs -> {OUT}")


if __name__ == "__main__":
    main()

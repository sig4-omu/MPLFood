#!/usr/bin/env python3
"""Volume-only (V) per-plate quantity-response panel for Qwen3.5-27B, mass (Figure 3 (b)).

Matches plot_quantity_panels.py --source qwen (same colorblind plate colors, markers,
5x5 equal-aspect axes, shared axis limit, title style). Volume-only points are aggregated
from the raw predictions with the same ratio-space definition as the other Qwen panels;
a self-check reproduces the menu+volume panel against the frozen points CSV.

    python analysis/plot_qwen_V_only.py <out prefix>   # writes <prefix>.png and .pdf
"""
import csv, json, collections, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "configs/nutrition/camera_ready/labels_by_capture.jsonl"   # only food mass is used
PRED = ROOT / "results/mllm_zero_shot/qwen27b/predictions.jsonl"
PTS_MASS = ROOT / "results/quantity_response/qwen27b/points_mass.csv"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "qwen_V_only_mass"
# Shared axis limit of Figure 3 (a)(b); see QWEN_PAPER_LIM in plot_quantity_panels.py.
PAPER_LIM = 1.36900575

LEVELS = ("025", "050", "075", "100")
PLATES = ("plate_a", "plate_b", "plate_c", "plate_d", "plate_f", "plate_g")
COLORS = {"plate_a": "#0072B2", "plate_b": "#D55E00", "plate_c": "#009E73",
          "plate_d": "#CC79A7", "plate_f": "#E69F00", "plate_g": "#56B4E9"}
PLATE_LABELS = {"plate_a": "P1", "plate_b": "P2", "plate_c": "P3",
                "plate_d": "P4", "plate_f": "P5", "plate_g": "P6"}


def agg(prior):
    """(plate, level) -> mean ratio (x, y) over recipes, uniform_leftover/fixed."""
    lab = {}
    for line in LAB.open():
        r = json.loads(line)
        if r["subset"] == "uniform_leftover" and r["condition"] == "fixed":
            lab[r["sample_id"]] = r
    denom = {(r["recipe_id"], r["plate_id"]): float(r["gt_mass_g"])
             for r in lab.values() if r["leftover"] == "100"}
    pred = {}
    for line in PRED.open():
        r = json.loads(line)
        if r.get("parse_ok") and r["prior"] == prior:
            pred[r["sample_id"]] = float(r["estimated_mass_g"])
    acc = collections.defaultdict(lambda: [[], []])
    for sid, r in lab.items():
        d = denom.get((r["recipe_id"], r["plate_id"]))
        if not d or d <= 0 or sid not in pred:
            continue
        acc[(r["plate_id"], r["leftover"])][0].append(float(r["gt_mass_g"]) / d)
        acc[(r["plate_id"], r["leftover"])][1].append(pred[sid] / d)
    return {k: (sum(v[0]) / len(v[0]), sum(v[1]) / len(v[1])) for k, v in acc.items()}


def selfcheck():
    """Reproduce panel (b) menu+volume from raw vs frozen CSV (max abs diff)."""
    mine = agg("menu_volume")
    ref = {(row["series"], row["level"]): float(row["y"])
           for row in csv.DictReader(PTS_MASS.open())
           if row["metric"] == "mass" and row["panel"] == "b"}
    d = max(abs(mine[k][1] - ref[k]) for k in ref)
    print(f"self-check menu+volume max |y_raw - y_csv| = {d:.4f}")


def draw(points, out, lim):
    fig, ax = plt.subplots(figsize=(5.0, 5.0), facecolor="white")
    for plate in PLATES:
        series = sorted((points[(plate, lv)] for lv in LEVELS
                         if (plate, lv) in points), key=lambda t: t[0])
        ax.plot([p[0] for p in series], [p[1] for p in series], marker="o",
                markersize=5.0, linewidth=2.0, color=COLORS[plate],
                label=PLATE_LABELS[plate])
    ax.plot([0, lim], [0, lim], "--", color="grey", linewidth=1.2, zorder=0)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("V: Mass", fontsize=12)
    ax.set_xlabel("Measured mass ratio")
    ax.set_ylabel("Predicted mass ratio")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(str(out) + ".png", dpi=300, facecolor="white")
    fig.savefig(str(out) + ".pdf", facecolor="white")
    plt.close(fig)


def main():
    selfcheck()
    pts = agg("volume_only")
    lim = PAPER_LIM
    print(f"shared axis lim = {lim:.3f}")
    draw(pts, OUT, lim)
    print("saved:", str(OUT) + ".png / .pdf")


if __name__ == "__main__":
    main()

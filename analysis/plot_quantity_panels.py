#!/usr/bin/env python3
"""Draw the single-panel quantity-response figures of the paper (Figure 3 (a), (c), (d)).

Inputs are the point CSVs in results/quantity_response/:
  --source qwen: qwen27b/  (written by benchmarks/mllm_zero_shot/scripts/plot_quantity_response.py)
      qwen_mass_image_only.png   Figure 3 (a), panel a of points_mass.csv
      qwen_mass_menu_volume.png  panel b of points_mass.csv (not in the paper)
      qwen_kcal_menu_volume.png  panel b of points_kcal.csv (not in the paper)
  --source supervised: supervised/       (written by benchmarks/nutrition_estimation/scripts/plot_quantity_response_supervised.py)
      single_mass_rgb.png        Figure 3 (c), ResNet-50, panel a of points_mass.csv
      single_mass_rgb_volume.png Figure 3 (d), ResNet V+ fusion, panel b of points_mass.csv
      single_kcal_rgb_volume.png panel b of points_kcal.csv (not in the paper)
Figure 3 (b) is drawn by plot_qwen_V_only.py. The three panels of one source share one axis limit: for
supervised, 1.05 x the largest point; for qwen, the fixed QWEN_PAPER_LIM below, which Figure 3 (a)(b) use.

    python analysis/plot_quantity_panels.py --source supervised \\
        --points-dir results/quantity_response/supervised --out-dir <new dir>
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LEVELS = ("025", "050", "075", "100")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
PLATE_LABELS = ("P1", "P2", "P3", "P4", "P5", "P6")
# Axis limit of the Qwen panels, Figure 3 (a)(b): 1.05 x the largest point over three Qwen panels, set by an
# unpublished energy panel. Kept fixed so that the paper's panels are reproduced exactly.
QWEN_PAPER_LIM = 1.36900575
SOURCES = {
    # series names in the point CSVs differ between the two plotting scripts
    "supervised": {"plates": ("a", "b", "c", "d", "f", "g"), "transparent_arg": True, "panels": [
        ("mass", "a", "RGB: Mass", "Measured mass ratio", "Predicted mass ratio", "single_mass_rgb.png"),
        ("mass", "b", "RGB+V: Mass", "Measured mass ratio", "Predicted mass ratio", "single_mass_rgb_volume.png"),
        ("kcal", "b", "RGB+V: Calories", "Reference calorie ratio", "Predicted calorie ratio", "single_kcal_rgb_volume.png")]},
    "qwen": {"plates": ("plate_a", "plate_b", "plate_c", "plate_d", "plate_f", "plate_g"), "transparent_arg": False, "panels": [
        ("mass", "a", "Image only: Mass", "Measured mass ratio", "Predicted mass ratio", "qwen_mass_image_only.png"),
        ("mass", "b", "Menu + V: Mass", "Measured mass ratio", "Predicted mass ratio", "qwen_mass_menu_volume.png"),
        ("kcal", "b", "Menu + V: Calories", "Reference calorie ratio", "Predicted calorie ratio", "qwen_kcal_menu_volume.png")]},
}


def read_panel(path: Path, metric: str, panel: str, plates) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [row for row in csv.DictReader(fh) if row["metric"] == metric and row["panel"] == panel]
    if {(row["series"], row["level"]) for row in rows} != {(p, lv) for p in plates for lv in LEVELS} or len(rows) != 24:
        raise ValueError(f"{path}: incomplete or duplicate plate-level grid for metric={metric}, panel={panel}")
    for row in rows:
        row["x"], row["y"] = float(row["x"]), float(row["y"])
    return rows


def draw(rows, plates, title, x_label, y_label, out: Path, lim: float, transparent_arg: bool) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 5.0), facecolor="white")
    for plate, color, label in zip(plates, COLORS, PLATE_LABELS):
        series = sorted((row for row in rows if row["series"] == plate), key=lambda row: LEVELS.index(row["level"]))
        ax.plot([row["x"] for row in series], [row["y"] for row in series],
                marker="o", markersize=5.0, linewidth=2.0, color=color, label=label)
    ax.plot([0, lim], [0, lim], "--", color="grey", linewidth=1.2, zorder=0)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.55)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    fig.tight_layout()
    # the two original scripts differed only in this argument; kept so the PNGs stay byte-identical
    fig.savefig(out, dpi=300, facecolor="white", **({"transparent": False} if transparent_arg else {}))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=sorted(SOURCES), required=True)
    parser.add_argument("--points-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    src = SOURCES[args.source]
    panels = [(read_panel(args.points_dir / f"points_{metric}.csv", metric, panel, src["plates"]), *rest)
              for metric, panel, *rest in src["panels"]]
    lim = (QWEN_PAPER_LIM if args.source == "qwen"
           else max(1.05, 1.05 * max(row["y"] for rows, *_ in panels for row in rows)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for rows, title, x_label, y_label, filename in panels:
        draw(rows, src["plates"], title, x_label, y_label, args.out_dir / filename, lim, src["transparent_arg"])
        print(args.out_dir / filename)


if __name__ == "__main__":
    main()

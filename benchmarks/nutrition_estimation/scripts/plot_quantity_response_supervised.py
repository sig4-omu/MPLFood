#!/usr/bin/env python3
"""Supervised quantity-response figures for the TRAINED regressors.

CPU-only, post-hoc plotting (no model load, no GPU, no torch). It reads the
frozen out-of-fold per-sample predictions CSV that the nutrition-estimation trainer already
wrote (``outputs/<name>/eval/predictions.csv``; it carries both gt
and pred for all five targets), and draws the SAME "quantity-response" curves
as the zero-shot figure: how predicted quantity tracks the actual
remaining quantity (as a fraction of the same recipe+plate's measured 100% GT)
as leftover increases.

It deliberately mirrors benchmarks/mllm_zero_shot/scripts/
plot_quantity_response.py so supervised (trained) and zero-shot figures are
directly comparable. The one structural difference: the zero-shot figure's comparison axis is
the prompt *prior*; here it is the *model variant* (RGB baseline vs $M_V$ fusion
vs RGB-D), which is the trained-model analogue of "no volume vs volume".

Axis definitions (per recipe r, plate p, leftover level l, model m):

    x = GT(r,p,l)        / GT(r,p,100)
    y = pred(r,p,l,m)    / GT(r,p,100)

The denominator is always the 100% GT for the SAME recipe and plate, for the
SAME metric. GT is from the CSV (measured mass; nutrients are table-derived).
Predictions never enter a denominator. Nominal 25/50/75/100 are never used as x.

Figures (one per metric: mass, kcal, fat, carb, protein), 3 panels each:
  (a) panel-a model (default RGB)    : one mean line per plate
  (b) panel-b model (default RGB+V)  : one mean line per plate, same colors
  (c) model comparison (all plates/recipes) with recipe-level bootstrap 95% CI
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import platform
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LEVEL_ORDER = ("025", "050", "075", "100")
DENOMINATOR_LEVEL = "100"
# metric_key -> (gt_column, pred_column, axis_label)
METRICS = {
    "mass": ("gt_remaining_mass_g", "pred_remaining_mass_g", "mass"),
    "kcal": ("gt_remaining_calories_kcal", "pred_remaining_calories_kcal", "energy (kcal)"),
    "fat": ("gt_remaining_fat_g", "pred_remaining_fat_g", "fat (g)"),
    "carb": ("gt_remaining_carbohydrate_g", "pred_remaining_carbohydrate_g", "carbohydrate (g)"),
    "protein": ("gt_remaining_protein_g", "pred_remaining_protein_g", "protein (g)"),
}
_SID_RE = re.compile(r"^(?P<recipe>recipe_.+?)_plate_(?P<plate>[a-z])_uniform_(?P<level>\d+)_fixed$")

_PLATE_COLORS = {
    "a": "#0072B2", "b": "#D55E00", "c": "#009E73",
    "d": "#CC79A7", "f": "#E69F00", "g": "#56B4E9",
}
_MODEL_COLORS = {
    "RGB": "#999999", "RGB-D": "#0072B2", "pseudo-depth": "#CC79A7", "RGB+V": "#D55E00",
}


class ValidationError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_hash() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=str(Path(__file__).resolve().parent)).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                               check=True, cwd=str(Path(__file__).resolve().parent)).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "UNKNOWN"


def _load_model_csv(path: Path, condition: str) -> dict[tuple[str, str, str], dict]:
    """Read one exp predictions.csv -> {(recipe,plate,level): {metric: (gt,pred)}}.

    Keeps only rows of the requested condition whose sample_id parses as a
    uniform_leftover fixed crop. Fails on duplicate (recipe,plate,level).
    """
    out: dict[tuple[str, str, str], dict] = {}
    with path.open() as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if str(row.get("condition")) != condition:
                continue
            m = _SID_RE.match(str(row.get("sample_id", "")))
            if not m:
                continue
            key = (m["recipe"], m["plate"], m["level"])
            if key in out:
                raise ValidationError(f"{path}: duplicate sample for {key}")
            vals = {}
            for mk, (gtc, prc, _) in METRICS.items():
                vals[mk] = (float(row[gtc]), float(row[prc]))
            out[key] = vals
    return out


def _denominators(model_data: dict[tuple[str, str, str], dict], metric: str) -> dict[tuple[str, str], float]:
    dens: dict[tuple[str, str], float] = {}
    for (recipe, plate, level), vals in model_data.items():
        if level != DENOMINATOR_LEVEL:
            continue
        dens[(recipe, plate)] = vals[metric][0]  # gt at 100%
    return dens


def build_points(models: dict[str, dict], metric: str):
    """Return list of dicts: {model, recipe, plate, level, x, y}; skip non-positive denom."""
    points = []
    skipped = 0
    for model_label, data in models.items():
        dens = _denominators(data, metric)
        for (recipe, plate, level), vals in data.items():
            den = dens.get((recipe, plate))
            if den is None or den <= 0:
                skipped += 1
                continue
            gt, pred = vals[metric]
            points.append({
                "model": model_label, "recipe": recipe, "plate": plate, "level": level,
                "x": gt / den, "y": pred / den,
            })
    return points, skipped


def agg_plate_level(points, model):
    buckets = defaultdict(list)
    for p in points:
        if p["model"] != model:
            continue
        buckets[(p["plate"], p["level"])].append((p["x"], p["y"]))
    rows = []
    for (plate, level), vals in buckets.items():
        xs = np.array([v[0] for v in vals]); ys = np.array([v[1] for v in vals])
        rows.append({"plate": plate, "level": level, "x": float(xs.mean()), "y": float(ys.mean()), "n": int(xs.size)})
    rows.sort(key=lambda r: (r["plate"], LEVEL_ORDER.index(r["level"])))
    return rows


def agg_model_level(points, models):
    buckets = defaultdict(list)
    for p in points:
        buckets[(p["model"], p["level"])].append((p["x"], p["y"]))
    rows = []
    for (model, level), vals in buckets.items():
        xs = np.array([v[0] for v in vals]); ys = np.array([v[1] for v in vals])
        rows.append({"model": model, "level": level, "x": float(xs.mean()), "y": float(ys.mean()), "n": int(xs.size)})
    rows.sort(key=lambda r: (models.index(r["model"]), LEVEL_ORDER.index(r["level"])))
    return rows


def bootstrap_ci(points, models, n_boot, seed, alpha=0.05):
    by_recipe = defaultdict(lambda: defaultdict(list))
    for p in points:
        by_recipe[p["recipe"]][(p["model"], p["level"])].append(p["y"])
    recipes = sorted(by_recipe)
    n = len(recipes)
    cells = [(m, lv) for m in models for lv in LEVEL_ORDER]
    sums = {c: np.zeros(n) for c in cells}
    cnts = {c: np.zeros(n) for c in cells}
    for ri, rec in enumerate(recipes):
        for c in cells:
            ys = by_recipe[rec].get(c)
            if ys:
                sums[c][ri] = float(np.sum(ys)); cnts[c][ri] = float(len(ys))
    rng = np.random.default_rng(seed)
    boot = {c: np.empty(n_boot) for c in cells}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        for c in cells:
            tot = cnts[c][idx].sum()
            boot[c][b] = (sums[c][idx].sum() / tot) if tot > 0 else np.nan
    out = {}
    for c in cells:
        v = boot[c][~np.isnan(boot[c])]
        if v.size:
            out[c] = (float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2))))
    return out


def _shared_range(rows_list, ci=None):
    vals = []
    for rows in rows_list:
        for r in rows:
            vals += [r["x"], r["y"]]
    if ci:
        for (_, _), (lo, hi) in ci.items():
            vals += [lo, hi]
    if not vals:
        return 0.0, 1.0
    lo, hi = min(vals + [0.0]), max(vals)
    span = hi - lo or 1.0
    return lo - 0.05 * span, hi + 0.05 * span


def _draw_plate_panel(ax, rows, title):
    for i, plate in enumerate(sorted({r["plate"] for r in rows})):
        pr = sorted([r for r in rows if r["plate"] == plate], key=lambda r: LEVEL_ORDER.index(r["level"]))
        ax.plot([r["x"] for r in pr], [r["y"] for r in pr], marker="o", markersize=4.5, linewidth=1.8,
                color=_PLATE_COLORS.get(plate, None), label=f"plate {plate}")
    ax.set_title(title)


def _draw_model_panel(ax, rows, ci, models, title):
    for model in models:
        pr = sorted([r for r in rows if r["model"] == model], key=lambda r: LEVEL_ORDER.index(r["level"]))
        color = _MODEL_COLORS.get(model, None)
        ax.plot([r["x"] for r in pr], [r["y"] for r in pr], marker="o", markersize=4.5, linewidth=1.8,
                color=color, label=model)
        for r in pr:
            b = ci.get((model, r["level"]))
            if b:
                ax.vlines(r["x"], b[0], b[1], color=color, linewidth=1.2, alpha=0.9)
    ax.set_title(title)


def make_figure(points, metric, models, panel_a, panel_b, n_boot, seed):
    rows_a = agg_plate_level(points, panel_a)
    rows_b = agg_plate_level(points, panel_b)
    rows_c = agg_model_level(points, models)
    ci = bootstrap_ci(points, models, n_boot, seed)
    lo, hi = _shared_range([rows_a, rows_b, rows_c], ci)
    label = METRICS[metric][2]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharex=True, sharey=True)
    _draw_plate_panel(axes[0], rows_a, f"(a) {panel_a} — per plate")
    _draw_plate_panel(axes[1], rows_b, f"(b) {panel_b} — per plate")
    _draw_model_panel(axes[2], rows_c, ci, models, "(c) model comparison (all plates/recipes)")
    for ax in axes:
        ax.plot([lo, hi], [lo, hi], "--", color="grey", linewidth=1.0, zorder=0)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"actual remaining {label}\n(GT fraction of 100%)")
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    axes[0].set_ylabel(f"predicted {label}\n(fraction of 100% GT)")
    fig.suptitle(f"Supervised quantity-response — {label} (trained, fixed / uniform_leftover)", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    return fig, {"a": rows_a, "b": rows_b, "c": rows_c, "ci": ci}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Supervised quantity-response figures (CPU-only).")
    p.add_argument("--model-csv", action="append", required=True, dest="model_csvs",
                   help="LABEL:path/to/exp/eval/predictions.csv  (repeatable)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--condition", default="fixed")
    p.add_argument("--panel-a-model", default="RGB")
    p.add_argument("--panel-b-model", default="RGB+V")
    p.add_argument("--metrics", nargs="+", default=list(METRICS))
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    spec = []
    for item in args.model_csvs:
        if ":" not in item:
            raise ValidationError(f"--model-csv must be LABEL:path, got {item!r}")
        label, path = item.split(":", 1)
        spec.append((label, Path(path)))
    models = [lbl for lbl, _ in spec]
    for pm in (args.panel_a_model, args.panel_b_model):
        if pm not in models:
            raise ValidationError(f"panel model {pm!r} not in provided models {models}")

    model_data = {}
    counts = {}
    for label, path in spec:
        if not path.is_file():
            raise ValidationError(f"missing predictions csv for {label}: {path}")
        model_data[label] = _load_model_csv(path, args.condition)
        counts[label] = len(model_data[label])
    print("Loaded per-model uniform/fixed rows:", counts)
    # consistency: all models should cover the same (recipe,plate,level) keys
    keysets = {label: set(d) for label, d in model_data.items()}
    base = keysets[models[0]]
    for label in models[1:]:
        if keysets[label] != base:
            only_a = len(base - keysets[label]); only_b = len(keysets[label] - base)
            print(f"  WARNING: key mismatch {models[0]} vs {label}: "
                  f"{only_a} only in first, {only_b} only in second")

    out_dir = args.out_dir
    if out_dir.exists() and any(out_dir.iterdir()) and not args.allow_overwrite:
        raise ValidationError(f"out-dir non-empty: {out_dir} (pass --allow-overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)

    provenance = {
        "script": "benchmarks/nutrition_estimation/scripts/plot_quantity_response_supervised.py",
        "git_hash": _git_hash(),
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "condition": args.condition, "panel_a_model": args.panel_a_model, "panel_b_model": args.panel_b_model,
        "bootstrap": args.bootstrap, "seed": args.seed,
        "models": [{"label": lbl, "path": str(pth), "sha256": _sha256(pth), "n_uniform_fixed": counts[lbl]}
                   for lbl, pth in spec],
        "outputs": [], "skipped_nonpositive_denominator": {},
    }

    written = []
    for metric in args.metrics:
        points, skipped = build_points(model_data, metric)
        provenance["skipped_nonpositive_denominator"][metric] = skipped
        fig, plotted = make_figure(points, metric, models, args.panel_a_model, args.panel_b_model,
                                   args.bootstrap, args.seed)
        png = out_dir / f"quantity_response_{metric}.png"
        pdf = out_dir / f"quantity_response_{metric}.pdf"
        fig.savefig(png, dpi=200); fig.savefig(pdf); plt.close(fig)
        # points CSV
        pc = out_dir / f"points_{metric}.csv"
        with pc.open("w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["metric", "panel", "series", "level", "x", "y", "n"])
            for r in plotted["a"]:
                w.writerow([metric, "a", r["plate"], r["level"], f"{r['x']:.6g}", f"{r['y']:.6g}", r["n"]])
            for r in plotted["b"]:
                w.writerow([metric, "b", r["plate"], r["level"], f"{r['x']:.6g}", f"{r['y']:.6g}", r["n"]])
            for r in plotted["c"]:
                w.writerow([metric, "c", r["model"], r["level"], f"{r['x']:.6g}", f"{r['y']:.6g}", r["n"]])
        written += [png.name, pdf.name, pc.name]
        provenance["outputs"] += [str(png), str(pdf), str(pc)]
        print(f"  {metric}: {len(points)} points, skipped(nonpos denom)={skipped}")

    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    written.append("provenance.json")
    print(f"git hash: {provenance['git_hash']}")
    print(f"Wrote {len(written)} files to {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValidationError as exc:
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

#!/usr/bin/env python3
"""Zero-shot MLLM estimation quantity-response figures for one MLLM.

This is a CPU-only, post-hoc plotting script. It reads frozen predictions and
frozen GT labels, joins them, and draws "quantity-response" curves: how the
model's predicted quantity tracks the *actual* remaining quantity as leftover
decreases, expressed as a fraction of the same recipe+plate's measured 100% GT.

It does NOT load any model, touch the GPU, train, or run inference. It only
aggregates JSONL on the CPU, runs a recipe-level percentile bootstrap, and
renders Matplotlib figures. `torch` is intentionally never imported.

Axis definitions (per row r=recipe, p=plate, l=nominal leftover level, q=prior):

    x_mass = GT_mass(r,p,l)        / GT_mass(r,p,100)
    y_mass = pred_mass(r,p,l,q)    / GT_mass(r,p,100)
    x_kcal = GT_kcal(r,p,l)        / GT_kcal(r,p,100)
    y_kcal = pred_kcal(r,p,l,q)    / GT_kcal(r,p,100)

The denominator is ALWAYS the 100% GT for the SAME recipe and plate. Mass GT is
the physically measured remaining mass; kcal GT is DERIVED from that mass via
the Japanese food-composition table (it is not directly measured). Predictions
are never used in any denominator. Nominal 25/50/75/100 are never used as an x
coordinate; the x axis is the GT ratio. Values are never clipped to [0,1] —
over-100% predictions are shown as-is. Only a grey dashed y=x reference line is
drawn; GT is not drawn as a separate series.

Figures (3 panels each), with axis ranges shared across all panels of a figure:
  (a) no_prior          : one mean line per plate (6 plates)
  (b) menu_volume       : one mean line per plate (6 plates), same plate colors
  (c) prior comparison  : one mean line per prior (all plates, all recipes),
                          with recipe-level percentile-bootstrap 95% CI bars.

Aggregation:
  (a)(b): per (plate, nominal level), average over recipes. The point's x is
          also the mean measured ratio over those recipes.
  (c)   : per (prior, nominal level), average over recipe AND plate. Vertical
          95% CI from a recipe-level percentile bootstrap (resample recipes
          with replacement; each sampled recipe carries ALL its plate/level/
          prior rows).

Fails loudly on: JSON parse failure, duplicate rows, missing rows, missing
priors, non-positive denominators, and sample-count mismatches.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# Matplotlib only — no torch, no GPU. Use a non-interactive backend so this
# runs headless inside the container.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Canonical prior order (also the legend order in panel (c)).
PRIOR_ORDER = ("no_prior", "menu_only", "volume_only", "menu_volume")
# Nominal leftover levels, low -> high, as they appear in sample ids / labels.
LEVEL_ORDER = ("025", "050", "075", "100")
DENOMINATOR_LEVEL = "100"

# Human-facing labels for the legend / titles.
PRIOR_LABELS = {
    "no_prior": "no prior",
    "menu_only": "menu only",
    "volume_only": "volume only",
    "menu_volume": "menu + volume",
}


class ValidationError(RuntimeError):
    """Raised when an input invariant is violated. Surfaced as a loud failure."""


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def _read_jsonl(path: Path) -> list[dict]:
    """Read JSONL, failing loudly with the offending line number on parse error."""
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValidationError(
                    f"{path}: JSON parse failure at line {lineno}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise ValidationError(
                    f"{path}: line {lineno} is not a JSON object (got {type(obj).__name__})"
                )
            rows.append(obj)
    return rows


def _git_hash() -> str:
    """Current git commit of the repo, or an explicit marker if unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=str(Path(__file__).resolve().parent),
        )
        head = out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "UNKNOWN (git unavailable)"
    # Note in provenance whether the tree had uncommitted changes.
    try:
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=str(Path(__file__).resolve().parent),
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        dirty = ""
    return head + ("-dirty" if dirty else "")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_number(value, where: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{where}: expected a number, got {value!r}")
    f = float(value)
    if f != f:  # NaN
        raise ValidationError(f"{where}: value is NaN")
    if positive and f <= 0:
        raise ValidationError(f"{where}: expected a positive value, got {f}")
    return f


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Point:
    """One joined (recipe, plate, level, prior) observation in ratio space."""

    recipe_id: str
    plate_id: str
    level: str
    prior: str
    x_mass: float
    y_mass: float
    x_kcal: float
    y_kcal: float


def _build_label_index(
    labels: list[dict], *, condition: str, subset: str, levels: tuple[str, ...]
) -> dict[str, dict]:
    """Filter labels to (condition, subset, level) and key by sample_id.

    Fails on duplicate sample_id within the filtered set.
    """
    want_levels = set(levels)
    index: dict[str, dict] = {}
    for row in labels:
        if str(row.get("condition")) != condition:
            continue
        if str(row.get("subset")) != subset:
            continue
        level = str(row.get("leftover"))
        if level not in want_levels:
            continue
        sid = str(row.get("sample_id"))
        if not sid:
            raise ValidationError("label row missing sample_id")
        if sid in index:
            raise ValidationError(f"duplicate label sample_id in filtered set: {sid}")
        for key in ("recipe_id", "plate_id", "gt_mass_g", "gt_kcal"):
            if key not in row:
                raise ValidationError(f"label {sid} missing required key: {key}")
        index[sid] = row
    return index


def _build_denominators(label_index: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """Map (recipe_id, plate_id) -> the measured 100% GT (mass, kcal).

    Fails if any (recipe, plate) has no 100% sample or a non-positive value, and
    if two 100% rows for the same (recipe, plate) disagree.
    """
    dens: dict[tuple[str, str], dict] = {}
    for sid, row in label_index.items():
        if str(row.get("leftover")) != DENOMINATOR_LEVEL:
            continue
        key = (str(row["recipe_id"]), str(row["plate_id"]))
        mass = _require_number(
            row["gt_mass_g"], f"denominator {sid} gt_mass_g", positive=True
        )
        kcal = _require_number(
            row["gt_kcal"], f"denominator {sid} gt_kcal", positive=True
        )
        if key in dens and (dens[key]["mass"] != mass or dens[key]["kcal"] != kcal):
            raise ValidationError(
                f"conflicting 100% denominators for {key}: "
                f"{dens[key]} vs mass={mass}, kcal={kcal}"
            )
        dens[key] = {"mass": mass, "kcal": kcal, "sample_id": sid}
    return dens


def _index_predictions(
    preds: list[dict], *, model: str, priors: tuple[str, ...]
) -> dict[tuple[str, str], dict]:
    """Filter predictions to model+priors and key by (sample_id, prior).

    Fails on duplicate (sample_id, prior) and on parse-failed / malformed rows.
    """
    want_priors = set(priors)
    index: dict[tuple[str, str], dict] = {}
    for row in preds:
        if str(row.get("model_id")) != model:
            continue
        prior = str(row.get("prior"))
        if prior not in want_priors:
            continue
        sid = str(row.get("sample_id"))
        if not sid:
            raise ValidationError("prediction row missing sample_id")
        if not bool(row.get("parse_ok", False)):
            raise ValidationError(
                f"prediction parse_ok is false for (sample_id={sid}, prior={prior})"
            )
        key = (sid, prior)
        if key in index:
            raise ValidationError(
                f"duplicate prediction for (sample_id={sid}, prior={prior})"
            )
        index[key] = row
    return index


def _check_counts(
    label_index: dict[str, dict],
    *,
    levels: tuple[str, ...],
    expected_base: int | None,
    expected_per_level: dict[str, int] | None,
) -> dict[str, int]:
    """Validate the base-sample totals and per-level counts. Returns the counts."""
    per_level: dict[str, int] = {lv: 0 for lv in levels}
    for row in label_index.values():
        per_level[str(row["leftover"])] += 1
    base = len(label_index)
    if expected_base is not None and base != expected_base:
        raise ValidationError(
            f"base sample count mismatch: got {base}, expected {expected_base}"
        )
    if expected_per_level is not None:
        for lv, want in expected_per_level.items():
            got = per_level.get(lv, 0)
            if got != want:
                raise ValidationError(
                    f"per-level count mismatch at level {lv}: got {got}, expected {want}"
                )
    return per_level


def build_points(
    label_index: dict[str, dict],
    pred_index: dict[tuple[str, str], dict],
    denominators: dict[tuple[str, str], dict],
    *,
    priors: tuple[str, ...],
    expected_pred_rows: int | None,
) -> list[Point]:
    """Join labels x predictions x denominators into ratio-space Points.

    One Point per (base sample, prior). Fails on any missing prior, missing
    denominator, or prediction-row total mismatch.
    """
    points: list[Point] = []
    used_pred_keys = 0
    for sid, lab in sorted(label_index.items()):
        rp = (str(lab["recipe_id"]), str(lab["plate_id"]))
        den = denominators.get(rp)
        if den is None:
            raise ValidationError(
                f"no 100% denominator for (recipe={rp[0]}, plate={rp[1]}) "
                f"needed by sample {sid}"
            )
        gt_mass = _require_number(lab["gt_mass_g"], f"label {sid} gt_mass_g")
        gt_kcal = _require_number(lab["gt_kcal"], f"label {sid} gt_kcal")
        x_mass = gt_mass / den["mass"]
        x_kcal = gt_kcal / den["kcal"]
        for prior in priors:
            pred = pred_index.get((sid, prior))
            if pred is None:
                raise ValidationError(
                    f"missing prediction for (sample_id={sid}, prior={prior})"
                )
            used_pred_keys += 1
            pm = _require_number(
                pred.get("estimated_mass_g"), f"pred {sid}/{prior} estimated_mass_g"
            )
            pk = _require_number(
                pred.get("estimated_kcal"), f"pred {sid}/{prior} estimated_kcal"
            )
            points.append(
                Point(
                    recipe_id=rp[0],
                    plate_id=rp[1],
                    level=str(lab["leftover"]),
                    prior=prior,
                    x_mass=x_mass,
                    y_mass=pm / den["mass"],
                    x_kcal=x_kcal,
                    y_kcal=pk / den["kcal"],
                )
            )
    # NOTE: pred_index legitimately contains more rows than we join here — the
    # predictions file holds every subset/condition for this model, while this
    # analysis joins only the filtered base samples (uniform_leftover/fixed) x
    # priors. So we do NOT require used_pred_keys == len(pred_index); we require
    # that every needed prediction exists (checked above) and that the joined
    # total matches the expected base x priors count.
    if expected_pred_rows is not None and used_pred_keys != expected_pred_rows:
        raise ValidationError(
            f"joined prediction rows mismatch: got {used_pred_keys}, "
            f"expected {expected_pred_rows}"
        )
    return points


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _metric_attrs(metric: str) -> tuple[str, str]:
    if metric == "mass":
        return "x_mass", "y_mass"
    if metric == "kcal":
        return "x_kcal", "y_kcal"
    raise ValueError(f"unknown metric: {metric}")


def aggregate_plate_level(
    points: list[Point], *, prior: str, metric: str, levels: tuple[str, ...]
) -> list[dict]:
    """Panels (a)/(b): per (plate, level) mean over recipes, for one prior.

    The point x is the mean measured GT ratio over the contributing recipes; the
    point y is the mean predicted ratio over the same recipes.
    """
    xa, ya = _metric_attrs(metric)
    buckets: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for pt in points:
        if pt.prior != prior:
            continue
        buckets[(pt.plate_id, pt.level)].append((getattr(pt, xa), getattr(pt, ya)))
    rows: list[dict] = []
    for (plate, level), vals in buckets.items():
        xs = np.array([v[0] for v in vals], dtype=float)
        ys = np.array([v[1] for v in vals], dtype=float)
        rows.append(
            {
                "plate_id": plate,
                "level": level,
                "x": float(xs.mean()),
                "y": float(ys.mean()),
                "n_recipes": int(xs.size),
            }
        )
    rows.sort(key=lambda r: (r["plate_id"], LEVEL_ORDER.index(r["level"])))
    return rows


def aggregate_prior_level(
    points: list[Point], *, metric: str, priors: tuple[str, ...]
) -> list[dict]:
    """Panel (c): per (prior, level) mean over recipe AND plate."""
    xa, ya = _metric_attrs(metric)
    buckets: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for pt in points:
        buckets[(pt.prior, pt.level)].append((getattr(pt, xa), getattr(pt, ya)))
    rows: list[dict] = []
    for (prior, level), vals in buckets.items():
        xs = np.array([v[0] for v in vals], dtype=float)
        ys = np.array([v[1] for v in vals], dtype=float)
        rows.append(
            {
                "prior": prior,
                "level": level,
                "x": float(xs.mean()),
                "y": float(ys.mean()),
                "n_obs": int(xs.size),
            }
        )
    rows.sort(key=lambda r: (priors.index(r["prior"]), LEVEL_ORDER.index(r["level"])))
    return rows


def bootstrap_prior_level_ci(
    points: list[Point],
    *,
    metric: str,
    priors: tuple[str, ...],
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> dict[tuple[str, str], tuple[float, float]]:
    """Recipe-level percentile bootstrap 95% CI on the panel-(c) mean y.

    Resampling unit is the recipe: on each replicate we draw len(recipes)
    recipes with replacement and keep ALL rows (every plate/level/prior) of
    each drawn recipe, then recompute the per-(prior, level) mean of y. The CI
    is the [alpha/2, 1-alpha/2] percentile of those replicate means.
    """
    _, ya = _metric_attrs(metric)
    # Group y-values by recipe -> (prior, level) -> list[y].
    by_recipe: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for pt in points:
        by_recipe[pt.recipe_id][(pt.prior, pt.level)].append(getattr(pt, ya))
    recipes = sorted(by_recipe)
    n_rec = len(recipes)

    # Precompute, per recipe and (prior, level), the sum and count of y so a
    # replicate mean is just summed sums / summed counts (keeps it fast & exact).
    cells = [(prior, lv) for prior in priors for lv in LEVEL_ORDER]
    sums = {c: np.zeros(n_rec) for c in cells}
    cnts = {c: np.zeros(n_rec) for c in cells}
    for ri, rec in enumerate(recipes):
        for c in cells:
            ys = by_recipe[rec].get(c)
            if ys:
                sums[c][ri] = float(np.sum(ys))
                cnts[c][ri] = float(len(ys))

    rng = np.random.default_rng(seed)
    boot = {c: np.empty(n_boot) for c in cells}
    for b in range(n_boot):
        idx = rng.integers(0, n_rec, size=n_rec)
        for c in cells:
            tot = cnts[c][idx].sum()
            boot[c][b] = (sums[c][idx].sum() / tot) if tot > 0 else np.nan

    out: dict[tuple[str, str], tuple[float, float]] = {}
    lo_q, hi_q = 100 * (alpha / 2), 100 * (1 - alpha / 2)
    for c in cells:
        vals = boot[c]
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            continue
        out[c] = (float(np.percentile(vals, lo_q)), float(np.percentile(vals, hi_q)))
    return out


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def _shared_ranges(series_xy: Iterable[tuple[float, float]]) -> tuple[float, float]:
    """Return (lo, hi) covering all x and y plus y=x, with a small margin."""
    vals = [v for xy in series_xy for v in xy]
    if not vals:
        return 0.0, 1.0
    lo, hi = min(vals), max(vals)
    lo = min(lo, 0.0)
    span = hi - lo or 1.0
    margin = 0.05 * span
    return lo - margin, hi + margin


# A fixed, color-blind-friendly palette for the 6 plates (shared by (a) and (b)).
_PLATE_COLORS = {
    "plate_a": "#0072B2",
    "plate_b": "#D55E00",
    "plate_c": "#009E73",
    "plate_d": "#CC79A7",
    "plate_f": "#E69F00",
    "plate_g": "#56B4E9",
}
_PRIOR_COLORS = {
    "no_prior": "#999999",
    "menu_only": "#0072B2",
    "volume_only": "#009E73",
    "menu_volume": "#D55E00",
}


def _plate_color(plate: str, fallback_idx: int) -> str:
    if plate in _PLATE_COLORS:
        return _PLATE_COLORS[plate]
    cycle = list(_PLATE_COLORS.values())
    return cycle[fallback_idx % len(cycle)]


def _draw_plate_panel(ax, rows: list[dict], title: str) -> None:
    plates = sorted({r["plate_id"] for r in rows})
    for i, plate in enumerate(plates):
        pr = [r for r in rows if r["plate_id"] == plate]
        pr.sort(key=lambda r: LEVEL_ORDER.index(r["level"]))
        xs = [r["x"] for r in pr]
        ys = [r["y"] for r in pr]
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            color=_plate_color(plate, i),
            label=plate.replace("plate_", "plate "),
        )
    ax.set_title(title)


def _draw_prior_panel(
    ax,
    rows: list[dict],
    ci: dict[tuple[str, str], tuple[float, float]],
    title: str,
    priors: tuple[str, ...],
) -> None:
    for prior in priors:
        pr = [r for r in rows if r["prior"] == prior]
        pr.sort(key=lambda r: LEVEL_ORDER.index(r["level"]))
        xs = [r["x"] for r in pr]
        ys = [r["y"] for r in pr]
        color = _PRIOR_COLORS.get(prior, None)
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            color=color,
            label=PRIOR_LABELS.get(prior, prior),
        )
        # Vertical 95% CI bars (recipe-level bootstrap) at each point.
        for r in pr:
            bounds = ci.get((prior, r["level"]))
            if bounds is None:
                continue
            lo, hi = bounds
            ax.vlines(r["x"], lo, hi, color=color, linewidth=1.2, alpha=0.9)
            ax.hlines(
                [lo, hi],
                r["x"] - 0.008,
                r["x"] + 0.008,
                color=color,
                linewidth=1.0,
                alpha=0.9,
            )
    ax.set_title(title)


def make_figure(
    points: list[Point],
    *,
    model_label: str,
    metric: str,
    priors: tuple[str, ...],
    levels: tuple[str, ...],
    n_boot: int,
    seed: int,
    panel_a_prior: str,
    panel_b_prior: str,
) -> tuple[plt.Figure, dict]:
    """Build the 3-panel figure for a metric and return (fig, plotted-data)."""
    rows_a = aggregate_plate_level(points, prior=panel_a_prior, metric=metric, levels=levels)
    rows_b = aggregate_plate_level(points, prior=panel_b_prior, metric=metric, levels=levels)
    rows_c = aggregate_prior_level(points, metric=metric, priors=priors)
    ci_c = bootstrap_prior_level_ci(
        points, metric=metric, priors=priors, n_boot=n_boot, seed=seed
    )

    # Shared axis range across all 3 panels of this figure (incl. CI extents).
    pairs: list[tuple[float, float]] = []
    for r in rows_a + rows_b + rows_c:
        pairs.append((r["x"], r["y"]))
    for (prior, level), (lo, hi) in ci_c.items():
        # find x for this prior/level
        xr = next((r["x"] for r in rows_c if r["prior"] == prior and r["level"] == level), None)
        if xr is not None:
            pairs.append((xr, lo))
            pairs.append((xr, hi))
    lo, hi = _shared_ranges(pairs)

    metric_label = "mass" if metric == "mass" else "energy (kcal)"
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharex=True, sharey=True)
    _draw_plate_panel(axes[0], rows_a, f"(a) {PRIOR_LABELS.get(panel_a_prior, panel_a_prior)} — per plate")
    _draw_plate_panel(axes[1], rows_b, f"(b) {PRIOR_LABELS.get(panel_b_prior, panel_b_prior)} — per plate")
    _draw_prior_panel(axes[2], rows_c, ci_c, "(c) prior comparison (all plates/recipes)", priors)

    for ax in axes:
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="grey", linewidth=1.0, zorder=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"actual remaining {metric_label}\n(GT fraction of 100%)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    axes[0].set_ylabel(f"predicted {metric_label}\n(fraction of 100% GT)")

    fig.suptitle(
        f"Zero-shot quantity-response — {metric_label} "
        f"({model_label}, fixed / uniform_leftover)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))

    plotted = {
        "panel_a": {"prior": panel_a_prior, "rows": rows_a},
        "panel_b": {"prior": panel_b_prior, "rows": rows_b},
        "panel_c": {"rows": rows_c, "ci": ci_c},
        "axis_range": [lo, hi],
    }
    return fig, plotted


# --------------------------------------------------------------------------- #
# Output writers
# --------------------------------------------------------------------------- #
def _write_points_csv(path: Path, metric: str, plotted: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "panel", "series", "level", "x", "y", "n"])
        for r in plotted["panel_a"]["rows"]:
            w.writerow([metric, "a", r["plate_id"], r["level"], f"{r['x']:.8g}", f"{r['y']:.8g}", r["n_recipes"]])
        for r in plotted["panel_b"]["rows"]:
            w.writerow([metric, "b", r["plate_id"], r["level"], f"{r['x']:.8g}", f"{r['y']:.8g}", r["n_recipes"]])
        for r in plotted["panel_c"]["rows"]:
            w.writerow([metric, "c", r["prior"], r["level"], f"{r['x']:.8g}", f"{r['y']:.8g}", r["n_obs"]])


def _write_ci_csv(path: Path, metric: str, plotted: dict) -> None:
    ci = plotted["panel_c"]["ci"]
    rows_c = plotted["panel_c"]["rows"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "prior", "level", "x", "mean_y", "ci_low", "ci_high"])
        for r in rows_c:
            bounds = ci.get((r["prior"], r["level"]))
            lo = "" if bounds is None else f"{bounds[0]:.8g}"
            hi = "" if bounds is None else f"{bounds[1]:.8g}"
            w.writerow([metric, r["prior"], r["level"], f"{r['x']:.8g}", f"{r['y']:.8g}", lo, hi])


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Zero-shot quantity-response figures (CPU-only, post-hoc)."
    )
    p.add_argument("--predictions", type=Path, required=True, help="predictions.jsonl")
    p.add_argument("--labels", type=Path, required=True, help="labels.jsonl")
    p.add_argument("--out-dir", type=Path, required=True, help="output dir (new)")
    p.add_argument("--model", required=True, help="model_id to select in predictions")
    p.add_argument("--condition", default="fixed")
    p.add_argument("--subset", default="uniform_leftover")
    p.add_argument("--priors", nargs="+", default=list(PRIOR_ORDER))
    p.add_argument("--levels", nargs="+", default=list(LEVEL_ORDER))
    p.add_argument("--panel-a-prior", default="no_prior")
    p.add_argument("--panel-b-prior", default="menu_volume")
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--expected-base", type=int, default=600, help="expected base sample count (set <0 to skip)"
    )
    p.add_argument(
        "--expected-per-level",
        nargs="+",
        default=["025:150", "050:150", "075:150", "100:150"],
        help="expected per-level counts as level:count (empty to skip)",
    )
    p.add_argument(
        "--spec",
        type=Path,
        default=None,
        help="optional spec.yaml to snapshot into <out-dir>/config_snapshot/ for provenance.",
    )
    p.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="permit writing into an existing out-dir (mirrors spec outputs.allow_overwrite).",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="validate + aggregate in memory; write NO outputs (input-validation mode).",
    )
    return p.parse_args(argv)


def _parse_per_level(spec: list[str]) -> dict[str, int] | None:
    if not spec:
        return None
    out: dict[str, int] = {}
    for item in spec:
        if ":" not in item:
            raise ValidationError(f"--expected-per-level entry must be level:count, got {item!r}")
        lv, cnt = item.split(":", 1)
        out[lv] = int(cnt)
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    priors = tuple(args.priors)
    levels = tuple(args.levels)

    for prior in (args.panel_a_prior, args.panel_b_prior):
        if prior not in priors:
            raise ValidationError(
                f"panel prior {prior!r} is not in --priors {priors}"
            )

    if not args.predictions.exists():
        raise ValidationError(f"predictions not found: {args.predictions}")
    if not args.labels.exists():
        raise ValidationError(f"labels not found: {args.labels}")

    expected_base = None if args.expected_base is not None and args.expected_base < 0 else args.expected_base
    expected_per_level = _parse_per_level(args.expected_per_level)

    labels = _read_jsonl(args.labels)
    preds = _read_jsonl(args.predictions)

    label_index = _build_label_index(
        labels, condition=args.condition, subset=args.subset, levels=levels
    )
    per_level = _check_counts(
        label_index,
        levels=levels,
        expected_base=expected_base,
        expected_per_level=expected_per_level,
    )
    denominators = _build_denominators(label_index)
    pred_index = _index_predictions(preds, model=args.model, priors=priors)

    expected_pred_rows = (
        len(label_index) * len(priors) if expected_base is not None else None
    )
    points = build_points(
        label_index,
        pred_index,
        denominators,
        priors=priors,
        expected_pred_rows=expected_pred_rows,
    )

    print("Input validation OK:")
    print(f"  base samples       : {len(label_index)}")
    print(f"  per-level counts   : {dict(sorted(per_level.items()))}")
    print(f"  (recipe,plate) dens: {len(denominators)}")
    print(f"  priors             : {list(priors)}")
    print(f"  joined point rows  : {len(points)} (= base x priors)")

    if args.check_only:
        print("check-only mode: no outputs written.")
        return 0

    out_dir = args.out_dir
    # Refuse to write into an existing dir unless --allow-overwrite was passed.
    if out_dir.exists() and any(out_dir.iterdir()) and not args.allow_overwrite:
        raise ValidationError(
            f"out-dir already exists and is non-empty: {out_dir}. "
            "Refusing to overwrite (pass --allow-overwrite to override; this "
            "mirrors spec outputs.allow_overwrite)."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    git_hash = _git_hash()

    # Config snapshot: copy the spec verbatim for provenance, if provided.
    config_snapshot_rel = None
    if args.spec is not None:
        if not args.spec.exists():
            raise ValidationError(f"--spec given but not found: {args.spec}")
        snap_dir = out_dir / "config_snapshot"
        snap_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.spec, snap_dir / args.spec.name)
        config_snapshot_rel = f"config_snapshot/{args.spec.name}"

    provenance = {
        "script": "benchmarks/mllm_zero_shot/scripts/plot_quantity_response.py",
        "git_hash": git_hash,
        "config_snapshot": config_snapshot_rel,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "args": {
            "predictions": str(args.predictions),
            "labels": str(args.labels),
            "out_dir": str(out_dir),
            "model": args.model,
            "condition": args.condition,
            "subset": args.subset,
            "priors": list(priors),
            "levels": list(levels),
            "panel_a_prior": args.panel_a_prior,
            "panel_b_prior": args.panel_b_prior,
            "bootstrap": args.bootstrap,
            "seed": args.seed,
            "expected_base": expected_base,
            "expected_per_level": expected_per_level,
        },
        "inputs": {
            "predictions": {
                "path": str(args.predictions),
                "sha256": _sha256(args.predictions),
                "bytes": args.predictions.stat().st_size,
            },
            "labels": {
                "path": str(args.labels),
                "sha256": _sha256(args.labels),
                "bytes": args.labels.stat().st_size,
            },
        },
        "counts": {
            "base_samples": len(label_index),
            "per_level": dict(sorted(per_level.items())),
            "denominators": len(denominators),
            "joined_points": len(points),
        },
        "outputs": [],
    }

    written: list[str] = []
    for metric in ("mass", "kcal"):
        fig, plotted = make_figure(
            points,
            model_label=args.model.split("/")[-1],
            metric=metric,
            priors=priors,
            levels=levels,
            n_boot=args.bootstrap,
            seed=args.seed,
            panel_a_prior=args.panel_a_prior,
            panel_b_prior=args.panel_b_prior,
        )
        png = out_dir / f"quantity_response_{metric}.png"
        pdf = out_dir / f"quantity_response_{metric}.pdf"
        fig.savefig(png, dpi=200)
        fig.savefig(pdf)
        plt.close(fig)
        points_csv = out_dir / f"points_{metric}.csv"
        ci_csv = out_dir / f"bootstrap_ci_{metric}.csv"
        _write_points_csv(points_csv, metric, plotted)
        _write_ci_csv(ci_csv, metric, plotted)
        written += [png.name, pdf.name, points_csv.name, ci_csv.name]
        provenance["outputs"].extend(
            [str(png), str(pdf), str(points_csv), str(ci_csv)]
        )

    prov_path = out_dir / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    written.append(prov_path.name)

    # Plain-text execution log (provenance: what ran, when, against what).
    log_lines = [
        f"git_hash         : {git_hash}",
        f"generated_utc    : {provenance['generated_utc']}",
        f"predictions      : {args.predictions} (sha256={provenance['inputs']['predictions']['sha256']})",
        f"labels           : {args.labels} (sha256={provenance['inputs']['labels']['sha256']})",
        f"model            : {args.model}",
        f"base_samples     : {len(label_index)}",
        f"per_level        : {dict(sorted(per_level.items()))}",
        f"joined_points    : {len(points)}",
        f"bootstrap/seed   : {args.bootstrap}/{args.seed}",
        f"config_snapshot  : {config_snapshot_rel}",
        f"outputs          : {written}",
    ]
    log_path = out_dir / "run.log"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    written.append(log_path.name)

    print(f"git hash: {git_hash}")
    print(f"Wrote {len(written)} files to {out_dir}:")
    for name in written:
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValidationError as exc:
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

"""Leftover-rate estimation leftover-rate metrics.

Single source for the formulas in ``docs/metric_definitions.md``:
overall ``MAE_total`` / ``PMAE_total`` and ingredient-wise ``MAE_ingredient`` /
``PMAE_ingredient``. MAE is the main metric (rate is already in ``[0,1]``); PMAE
is supplementary and unstable when the mean rate is small.

**Overall and ingredient-wise are reported separately, and every result is
per evaluation setting** (main fixed / robustness-1 noisy / robustness-2
ingredient_removed) — never merged into one score (benchmark rule).

Inputs (one evaluation setting):
* ``total_true`` / ``total_pred``: shape ``(N,)`` or ``(N, 1)`` in ``[0,1]``.
* ``ing_true`` / ``ing_pred``: shape ``(N, k_max)`` in ``[0,1]``.
* ``ing_mask``: shape ``(N, k_max)``, 1 for the recipe's real ingredients, 0 for
  padding (variable K). All ingredient metrics are computed under this mask.

All functions return plain Python types so results serialize straight to JSON.
"""
from __future__ import annotations

import numpy as np


def _flat(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64).reshape(-1)


def _2d(a, k) -> np.ndarray:
    return np.asarray(a, dtype=np.float64).reshape(-1, k)


# --------------------------------------------------------------------------- #
# Overall leftover rate
# --------------------------------------------------------------------------- #
def overall_metrics(total_true, total_pred) -> dict[str, float]:
    yt, yp = _flat(total_true), _flat(total_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: {yt.shape} vs {yp.shape}")
    mae = float(np.mean(np.abs(yp - yt)))
    gt_mean = float(np.mean(yt))
    pmae = float(mae / gt_mean) if gt_mean != 0 else float("nan")
    return {"mae": mae, "pmae": pmae, "gt_mean": gt_mean, "n": int(yt.size)}


# --------------------------------------------------------------------------- #
# Ingredient-wise leftover rate (masked, variable K)
# --------------------------------------------------------------------------- #
def ingredient_metrics(ing_true, ing_pred, ing_mask) -> dict[str, float]:
    """``MAE_ing = mean_i ( (1/K_i) Σ_k mask_{i,k} |ŷ_{i,k} - y_{i,k}| )``.

    Per-pair mean over that recipe's real ingredients, then mean over pairs
    (matches ``docs/metric_definitions.md``). Pairs with K_i = 0 (should
    not happen) are skipped. PMAE normalizes by the masked GT mean.
    """
    m = np.asarray(ing_mask, dtype=np.float64)
    k = m.shape[-1] if m.ndim == 2 else int(m.size)
    m = _2d(m, k)
    yt, yp = _2d(ing_true, k), _2d(ing_pred, k)
    err = np.abs(yp - yt) * m
    k_per_pair = m.sum(axis=1)
    valid = k_per_pair > 0
    per_pair = np.zeros(err.shape[0], dtype=np.float64)
    per_pair[valid] = err[valid].sum(axis=1) / k_per_pair[valid]
    mae = float(np.mean(per_pair[valid])) if valid.any() else float("nan")
    total_mask = m.sum()
    gt_mean = float((yt * m).sum() / total_mask) if total_mask > 0 else 0.0
    pmae = float(mae / gt_mean) if gt_mean != 0 else float("nan")
    return {"mae": mae, "pmae": pmae, "gt_mean": gt_mean,
            "n_pairs": int(valid.sum()), "n_ing": int(total_mask)}


# --------------------------------------------------------------------------- #
# One setting bundle + fold aggregation
# --------------------------------------------------------------------------- #
def compute_setting(total_true, total_pred, ing_true, ing_pred, ing_mask) -> dict:
    """Full metric bundle for ONE evaluation setting (kept separate from others)."""
    return {
        "overall": overall_metrics(total_true, total_pred),
        "ingredient": ingredient_metrics(ing_true, ing_pred, ing_mask),
    }


def _agg(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    return {"mean": float(np.nanmean(a)), "std": float(np.nanstd(a)),
            "per_fold": [float(x) for x in a]}


def aggregate_folds(fold_results: list[dict]) -> dict:
    """Aggregate per-fold ``compute_setting`` bundles as mean ± std (reported form).

    All folds passed here must be the SAME evaluation setting.
    """
    if not fold_results:
        return {}
    out = {"n_folds": len(fold_results), "overall": {}, "ingredient": {}}
    for level in ("overall", "ingredient"):
        for metric in ("mae", "pmae"):
            out[level][metric] = _agg([r[level][metric] for r in fold_results])
    return out

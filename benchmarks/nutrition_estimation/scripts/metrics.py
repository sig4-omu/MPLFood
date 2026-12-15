"""Supervised nutrition estimation regression metrics.

Single source for the metric formulas in ``docs/metric_definitions.md``:
per-target MAE / PMAE / RMSE and the main metric Mean PMAE.

All functions take ``y_true`` / ``y_pred`` of shape ``(N, N_TARGETS)`` in the
fixed target order of ``data.TARGETS`` and return plain Python dicts/floats so
results serialize straight to JSON.
"""
from __future__ import annotations

import numpy as np

from data import TARGETS


def _as2d(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(-1, len(TARGETS))
    return a


def per_target_metrics(y_true, y_pred) -> dict[str, dict[str, float]]:
    """Return {target_name: {mae, pmae, rmse, gt_mean}} for each target."""
    yt = _as2d(y_true)
    yp = _as2d(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: {yt.shape} vs {yp.shape}")
    out: dict[str, dict[str, float]] = {}
    err = yp - yt
    for j, name in enumerate(TARGETS):
        mae = float(np.mean(np.abs(err[:, j])))
        rmse = float(np.sqrt(np.mean(err[:, j] ** 2)))
        gt_mean = float(np.mean(yt[:, j]))
        # PMAE normalizes by the GT mean of the SAME target on the SAME test set.
        pmae = float(mae / gt_mean) if gt_mean != 0 else float("nan")
        out[name] = {"mae": mae, "pmae": pmae, "rmse": rmse, "gt_mean": gt_mean}
    return out


def mean_pmae(per_target: dict[str, dict[str, float]]) -> float:
    """Mean of PMAE over the 5 targets (main metric). NaNs are ignored."""
    vals = [m["pmae"] for m in per_target.values()]
    return float(np.nanmean(vals))


def compute_all(y_true, y_pred) -> dict:
    """Full metric bundle for one evaluation set."""
    pt = per_target_metrics(y_true, y_pred)
    return {
        "n": int(_as2d(y_true).shape[0]),
        "per_target": pt,
        "mean_pmae": mean_pmae(pt),
    }


def aggregate_folds(fold_results: list[dict]) -> dict:
    """Aggregate a metric across folds as mean ± std (the reported form).

    Aggregates ``mean_pmae`` and each target's PMAE / MAE / RMSE across folds.
    """
    if not fold_results:
        return {}
    mean_pmaes = np.array([r["mean_pmae"] for r in fold_results], dtype=np.float64)
    agg: dict = {
        "n_folds": len(fold_results),
        "mean_pmae": {
            "mean": float(np.mean(mean_pmaes)),
            "std": float(np.std(mean_pmaes)),
            "per_fold": [float(x) for x in mean_pmaes],
        },
        "per_target": {},
    }
    for name in TARGETS:
        pmaes = np.array(
            [r["per_target"][name]["pmae"] for r in fold_results], dtype=np.float64
        )
        maes = np.array(
            [r["per_target"][name]["mae"] for r in fold_results], dtype=np.float64
        )
        rmses = np.array(
            [r["per_target"][name]["rmse"] for r in fold_results], dtype=np.float64
        )
        agg["per_target"][name] = {
            "pmae_mean": float(np.nanmean(pmaes)),
            "pmae_std": float(np.nanstd(pmaes)),
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes)),
            "rmse_mean": float(np.mean(rmses)),
            "rmse_std": float(np.std(rmses)),
        }
    return agg

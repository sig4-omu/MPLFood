"""Shared helpers for nutrition estimation train/eval: provenance, target standardization, IO."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np


def git_hash(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        # ``git diff --quiet`` misses untracked implementation files.  The
        # porcelain status covers tracked modifications and untracked files,
        # which is what experiment provenance needs.
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain=v1"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip() + ("-dirty" if status.strip() else "")
    except Exception:
        return "unknown"


def target_stats(records) -> dict:
    """Per-target mean/std over a record list (for standardized regression)."""
    ys = np.stack([r.targets for r in records]).astype(np.float64)
    mean = ys.mean(axis=0)
    std = ys.std(axis=0)
    std[std < 1e-6] = 1.0  # guard zero-variance (e.g. tiny sets)
    return {"mean": mean.tolist(), "std": std.tolist()}


def standardize(y: np.ndarray, stats: dict) -> np.ndarray:
    return (y - np.asarray(stats["mean"])) / np.asarray(stats["std"])


def destandardize(y: np.ndarray, stats: dict) -> np.ndarray:
    return y * np.asarray(stats["std"]) + np.asarray(stats["mean"])


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))

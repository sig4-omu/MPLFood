"""Shared helpers for leftover-rate estimation train/eval: provenance + JSON IO.

Leftover rates are already in ``[0,1]`` and the model squashes outputs with
sigmoid, so (unlike nutrition estimation) no target standardization is needed.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def git_hash(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        dirty = subprocess.call(
            ["git", "-C", str(repo_root), "diff", "--quiet"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return out.decode().strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))

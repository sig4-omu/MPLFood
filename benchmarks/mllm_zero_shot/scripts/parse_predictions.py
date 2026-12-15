"""Parse MLLM raw outputs into numeric predictions.

Input JSONL rows should contain at least ``sample_id`` and either ``raw_text`` or
``response``.  Optional fields such as ``model_id`` and ``prior`` are preserved.
Output rows contain ``estimated_mass_g`` and ``estimated_kcal`` when parsing
succeeds, plus a ``parse_ok`` flag for filtering/reporting.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from common import read_jsonl, write_jsonl


_MASS_PATTERNS = (
    re.compile(r'"total_mass_g"\s*:\s*([-+]?\d+(?:\.\d+)?)', re.I),
    re.compile(r"total[_\s-]*mass[^0-9+-]*([-+]?\d+(?:\.\d+)?)\s*g\b", re.I),
    re.compile(r"mass[^0-9+-]*([-+]?\d+(?:\.\d+)?)\s*g\b", re.I),
)
_KCAL_PATTERNS = (
    re.compile(r'"total_energy_kcal"\s*:\s*([-+]?\d+(?:\.\d+)?)', re.I),
    re.compile(r"total[_\s-]*energy[^0-9+-]*([-+]?\d+(?:\.\d+)?)\s*kcal\b", re.I),
    re.compile(r"calor(?:y|ies)[^0-9+-]*([-+]?\d+(?:\.\d+)?)\s*kcal\b", re.I),
    re.compile(r"energy[^0-9+-]*([-+]?\d+(?:\.\d+)?)\s*kcal\b", re.I),
)


def _json_object(text: str) -> dict | None:
    text = text.strip()
    if not text:
        return None
    candidates = [text]
    if "{" in text and "}" in text:
        candidates.append(text[text.find("{"): text.rfind("}") + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_estimate(text: str) -> tuple[float | None, float | None, str]:
    obj = _json_object(text)
    if obj is not None:
        mass = obj.get("total_mass_g")
        kcal = obj.get("total_energy_kcal")
        if mass is not None and kcal is not None:
            return float(mass), float(kcal), "json"

    mass = None
    kcal = None
    for pat in _MASS_PATTERNS:
        m = pat.search(text)
        if m:
            mass = float(m.group(1))
            break
    for pat in _KCAL_PATTERNS:
        m = pat.search(text)
        if m:
            kcal = float(m.group(1))
            break
    method = "regex" if mass is not None and kcal is not None else "failed"
    return mass, kcal, method


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Parse MLLM raw outputs.")
    p.add_argument("--raw", type=Path, required=True, help="JSONL with raw_text/response")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rows = []
    for row in read_jsonl(args.raw):
        text = str(row.get("raw_text", row.get("response", "")))
        mass, kcal, method = parse_estimate(text)
        out = {
            k: row.get(k)
            for k in ("sample_id", "recipe_id", "plate_id", "leftover", "prior", "model_id")
            if k in row
        }
        out.update(
            {
                "estimated_mass_g": mass,
                "estimated_kcal": kcal,
                "parse_ok": mass is not None and kcal is not None,
                "parse_method": method,
                "raw_text": text,
            }
        )
        rows.append(out)
    n = write_jsonl(args.out, rows)
    ok = sum(1 for r in rows if r["parse_ok"])
    print({"n": n, "parse_ok": ok, "parse_failed": n - ok})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

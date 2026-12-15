"""Tests for metrics.py condition/subset filtering (Table 3 main subset).

Run:
    python3 benchmarks/mllm_zero_shot/scripts/test_metrics_filter.py

No GPU, no inference. Builds tiny synthetic predictions+labels, runs metrics.py
as a subprocess with and without filters, and asserts:
  (A) with --filter-condition/--filter-subset, CV and PMAE use the SAME subset
      (PMAE pred rows == filtered count; every CV cell is in that subset);
  (B) without filters, the aggregate is unchanged (all rows retained);
  (C) noisy and auxiliary subsets do not leak into the uniform-fixed output.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "metrics.py"


def _w(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _label(sid, recipe, subset, leftover, state, condition, plate, m, k):
    return {
        "sample_id": sid, "recipe_id": recipe, "subset": subset, "leftover": leftover,
        "ingredient_state": state, "condition": condition, "plate_id": plate,
        "gt_mass_g": m, "gt_kcal": k,
    }


def _pred(sid, mass, kcal, model="M", prior="no_prior"):
    return {"sample_id": sid, "model_id": model, "prior": prior,
            "estimated_mass_g": mass, "estimated_kcal": kcal, "parse_ok": True}


def build_synthetic(d: Path):
    labels, preds = [], []
    # fixed / uniform_leftover: r1 x 050 on plates a,b,c  (valid CV cell, 3 units)
    for plate in "abc":
        sid = f"r1_{plate}_uniform_050_fixed"
        labels.append(_label(sid, "r1", "uniform_leftover", "050", "", "fixed", plate, 100.0, 150.0))
        preds.append(_pred(sid, 90.0, 140.0))
    # fixed / uniform_leftover: r2 x 100 on plates a,b  (valid CV cell, 2 units)
    for plate in "ab":
        sid = f"r2_{plate}_uniform_100_fixed"
        labels.append(_label(sid, "r2", "uniform_leftover", "100", "", "fixed", plate, 200.0, 300.0))
        preds.append(_pred(sid, 210.0, 280.0))
    # fixed / ingredient_only: r1 carrot on a single plate (invalid CV cell)
    sid = "r1_a_only_carrot_050_fixed"
    labels.append(_label(sid, "r1", "ingredient_only", "050", "carrot", "fixed", "a", 20.0, 8.0))
    preds.append(_pred(sid, 25.0, 10.0))
    # noisy / uniform_leftover: r1 x 050 plate a, 2 captures (invalid for plate axis)
    for noise in (1, 2):
        sid = f"r1_a_uniform_050_noisy_noise_{noise}"
        labels.append(_label(sid, "r1", "uniform_leftover", "050", "", "noisy", "a", 100.0, 150.0))
        preds.append(_pred(sid, 95.0, 145.0))

    lp, pp = d / "labels.jsonl", d / "preds.jsonl"
    _w(lp, labels)
    _w(pp, preds)
    return lp, pp  # 8 joined rows total


def run_metrics(preds, labels, out, extra):
    cmd = [sys.executable, str(SCRIPT), "--predictions", str(preds), "--labels", str(labels),
           "--out-dir", str(out), "--consistency-axis", "plate", "--min-units", "2", *extra]
    subprocess.run(cmd, check=True)
    return (_read(out / "metrics_summary.jsonl"),
            _read(out / "metrics_by_cell.jsonl"),
            json.loads((out / "metrics_meta.json").read_text()))


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        labels, preds = build_synthetic(d)

        # (A)+(C) filtered: fixed / uniform_leftover
        s_f, c_f, m_f = run_metrics(preds, labels, d / "filt",
                                    ["--filter-condition", "fixed", "--filter-subset", "uniform_leftover"])
        assert len(s_f) == 1, f"expected 1 summary row (1 prior, fixed), got {len(s_f)}"
        row = s_f[0]
        assert row["condition"] == "fixed", row
        # PMAE uses filtered pred rows only: 3 (r1) + 2 (r2) = 5
        assert row["n_prediction_rows"] == 5, f"PMAE pred rows should be 5, got {row['n_prediction_rows']}"
        assert row["n_cells"] == 2 and row["n_valid_cv_cells"] == 2, row
        # CV cells must all be in the SAME subset/condition as PMAE (no leak):
        assert {r["condition"] for r in c_f} == {"fixed"}, "noisy leaked into filtered cells"
        assert {r["subset"] for r in c_f} == {"uniform_leftover"}, "aux subset leaked into filtered cells"
        # provenance of exclusions
        assert m_f["n_joined_before_filter"] == 8 and m_f["n_joined_after_filter"] == 5, m_f
        assert m_f["excluded_by_condition_subset"] == {
            "fixed/ingredient_only": 1, "noisy/uniform_leftover": 2}, m_f["excluded_by_condition_subset"]
        print("OK (A)+(C): filtered CV & PMAE share fixed/uniform_leftover (5 rows, 2 cells); no leak.")

        # (B) no filter: behavior unchanged -> all 8 rows retained, both conditions present
        s_n, c_n, m_n = run_metrics(preds, labels, d / "nofilt", [])
        assert m_n["n_joined_before_filter"] == 8 and m_n["n_joined_after_filter"] == 8, m_n
        assert m_n["excluded_by_condition_subset"] == {}, m_n
        by_cond = {r["condition"]: r for r in s_n}
        assert set(by_cond) == {"fixed", "noisy"}, f"expected fixed+noisy summary rows, got {set(by_cond)}"
        # the pre-fix inconsistency: fixed PMAE mixes uniform(5)+ingredient(1)=6 rows
        assert by_cond["fixed"]["n_prediction_rows"] == 6, by_cond["fixed"]
        assert by_cond["noisy"]["n_prediction_rows"] == 2, by_cond["noisy"]
        # cells span both subsets when unfiltered
        assert {r["subset"] for r in c_n} == {"uniform_leftover", "ingredient_only"}, \
            {r["subset"] for r in c_n}
        print("OK (B): no-filter unchanged (8 rows; fixed=6 / noisy=2 pred rows; both subsets present).")

    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

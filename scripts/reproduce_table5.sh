#!/usr/bin/env bash
# Supervised leftover-rate estimation (Table 5): trains and evaluates the four models with the
# configs in configs/experiments/. Each run writes outputs/<name>/ and refuses to start if that
# directory exists.
#
#   bash scripts/reproduce_table5.sh                     # all four models
#   bash scripts/reproduce_table5.sh swin_t_same_plate             # selected models
set -Eeuo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
PYTHON="${PYTHON:-python3}"

EXPERIMENTS=("$@")
if [[ "${#EXPERIMENTS[@]}" -eq 0 ]]; then
    EXPERIMENTS=(resnet50_same_plate resnet50_cross_plate30 swin_t_same_plate swin_t_cross_plate30)
fi
for exp in "${EXPERIMENTS[@]}"; do
    case "${exp}" in
        resnet50_same_plate|resnet50_cross_plate30|swin_t_same_plate|swin_t_cross_plate30) ;;
        *) echo "not a Table 5 experiment: ${exp}" >&2; exit 2 ;;
    esac
done
for exp in "${EXPERIMENTS[@]}"; do
    "${PYTHON}" scripts/run_experiment.py "configs/experiments/${exp}.yaml"
done

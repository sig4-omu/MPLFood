#!/usr/bin/env bash
# Leave-one-plate-out evaluation of the camera-ready paper (supplementary Tables 6, 7), camera-ready labels.
# These are the arguments of the run stored in results/supplementary/lopo_swin/ (see its run-time
# config in docs/EXPERIMENT_CONDITIONS.md). train_lopo.py would write into an existing directory,
# so this wrapper refuses to start when the output path exists.
#
#   bash scripts/reproduce_lopo.sh --check-only        # split / leak check, no training
#   CONFIRM_LOPO=1 bash scripts/reproduce_lopo.sh   # full run (~1.7 h on one GPU)
set -Eeuo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python3}"
CROPS="${MPLFOOD_CROPS:-/data/crops}"
GT="configs/nutrition/camera_ready/gt_by_sample.jsonl"
GT_SHA256="a6c8a28e5d183d5fe94bc59a6d7b433de88b2c3bcbe563c40552da39ad62f952"
OUT="outputs/lopo_swin"

echo "${GT_SHA256}  ${GT}" | sha256sum -c -
CHECK_ONLY=0
[[ "${1:-}" == "--check-only" ]] && CHECK_ONLY=1
if [[ "${CHECK_ONLY}" -eq 0 ]]; then
    if [[ "${CONFIRM_LOPO:-0}" != "1" ]]; then
        echo "Refusing to train without explicit confirmation. Run with: CONFIRM_LOPO=1 bash $0" >&2
        exit 2
    fi
    if [[ -e "${OUT}" ]]; then
        echo "Refusing to overwrite existing ${OUT}" >&2
        exit 1
    fi
fi

[[ "${CHECK_ONLY}" -eq 0 ]] && nvidia-smi
ARGS=(--crops-root "${CROPS}" --gt "${GT}" --folds-file configs/folds_5fold.json
      --recipe-map configs/nutrition/camera_ready/recipe_foodcode_map.json --out-dir "${OUT}"
      --epochs 50 --img-size 224 --batch-size 32 --num-workers 8 --seed 0 --n-val-recipes 4)
if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    ARGS+=(--check-only --out-dir outputs/lopo_check)
fi
"${PYTHON}" benchmarks/nutrition_estimation/scripts/train_lopo.py "${ARGS[@]}"
if [[ "${CHECK_ONLY}" -eq 0 ]]; then
    # TABLES.md; its Table S2 also reads outputs/swin_t_rgb and outputs/swin_t_mv_fusion (reproduce_table4.sh).
    if [[ -e outputs/swin_t_rgb/eval/metrics.json && -e outputs/swin_t_mv_fusion/eval/metrics.json ]]; then
        "${PYTHON}" analysis/aggregate_lopo.py
    else
        echo "Skipping analysis/aggregate_lopo.py: run swin_t_rgb and swin_t_mv_fusion first." >&2
    fi
fi

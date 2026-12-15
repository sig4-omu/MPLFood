#!/usr/bin/env bash
# Supervised nutrition estimation (Table 4 and supplementary Table 5): trains and evaluates
# the ten models with the configs in configs/experiments/. Each run writes outputs/<name>/ and
# refuses to start if that directory exists.
#
#   bash scripts/reproduce_table4.sh                     # all ten models
#   bash scripts/reproduce_table4.sh resnet50_mv_fusion swin_t_mv_fusion     # selected models
#
# omnifood8k_pseudo_depth (OmniFood8K) needs the upstream code and backbone weights
# (bash scripts/fetch_literature_methods.sh --with-omni-weights) and the pseudo-depth maps
# (benchmarks/nutrition_estimation/scripts/build_pseudo_depth.py). The preflight below checks the inputs of
# the literature methods (nutrition5k_rgbd, omnifood8k_pseudo_depth) before they run.
set -Eeuo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
PYTHON="${PYTHON:-python3}"

EXPERIMENTS=("$@")
if [[ "${#EXPERIMENTS[@]}" -eq 0 ]]; then
    EXPERIMENTS=(inceptionv3_rgb resnet50_rgb convnext_t_rgb swin_t_rgb nutrition5k_rgbd resnet50_rgbd_fusion swin_t_rgbd_fusion omnifood8k_pseudo_depth resnet50_mv_fusion swin_t_mv_fusion)
fi
for exp in "${EXPERIMENTS[@]}"; do
    case "${exp}" in
        resnet50_rgb|inceptionv3_rgb|convnext_t_rgb|swin_t_rgb|resnet50_rgbd_fusion|resnet50_mv_fusion|nutrition5k_rgbd|omnifood8k_pseudo_depth|swin_t_rgbd_fusion|swin_t_mv_fusion) ;;
        *) echo "not a Table 4 experiment: ${exp}" >&2; exit 2 ;;
    esac
done

LITERATURE=()
for exp in "${EXPERIMENTS[@]}"; do
    [[ "${exp}" == nutrition5k_rgbd || "${exp}" == omnifood8k_pseudo_depth ]] && LITERATURE+=("${exp}")
done
if [[ "${#LITERATURE[@]}" -gt 0 ]]; then
    "${PYTHON}" scripts/preflight_literature_methods.py --require-omni-weights "${LITERATURE[@]}"
fi
for exp in "${EXPERIMENTS[@]}"; do
    "${PYTHON}" scripts/run_experiment.py "configs/experiments/${exp}.yaml"
done

#!/usr/bin/env bash
set -Eeuo pipefail

# Sequential zero-shot inference for the three paper MLLMs (Table 3) using the frozen
# manifest configs/mllm_manifests/manifest/. Metrics are computed with the camera-ready labels.
# The manifests give image paths under /data/crops/ (the crops mount of the Docker container);
# outside the container, make /data/crops point to your crops directory.
#
# Preflight:
#   bash scripts/reproduce_table3.sh --preflight-only
#
# Full run:
#   CONFIRM_MLLM=1 bash scripts/reproduce_table3.sh
#
# Selected models:
#   CONFIRM_MLLM=1 bash scripts/reproduce_table3.sh \
#     --models qwen internvl
#
# The predictions Table 3 uses for the 164 ingredient-removal captures come from a second run on
# configs/mllm_manifests/manifest_menu_without_seasonings/ (no seasoning names in the menu cue):
#   CONFIRM_MLLM=1 bash scripts/reproduce_table3.sh --without-seasonings

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python3}"
MANIFEST="configs/mllm_manifests/manifest/inference_manifest.jsonl"
LABELS="configs/nutrition/camera_ready/labels_by_capture.jsonl"
MANIFEST_SHA256="4111cd732729c6abca9ebd31cab0ff62bfdc82edb166c5578b59478a35790ef7"
RUNNER="benchmarks/mllm_zero_shot/scripts/run_hf_mllm_baseline.py"
PARSER="benchmarks/mllm_zero_shot/scripts/parse_predictions.py"
METRICS="benchmarks/mllm_zero_shot/scripts/metrics.py"
MODELS=(qwen internvl gemma)
PREFLIGHT_ONLY=0
OUT_SUFFIX=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --preflight-only)
            PREFLIGHT_ONLY=1
            shift
            ;;
        --without-seasonings)
            MANIFEST="configs/mllm_manifests/manifest_menu_without_seasonings/inference_manifest.jsonl"
            MANIFEST_SHA256="8ca768e658504bc4a31d17e46da153e714e6c24ddc425d223b3bacd27f5c6cda"
            OUT_SUFFIX="_without_seasonings"
            shift
            ;;
        --models)
            shift
            MODELS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do
                case "$1" in
                    qwen|internvl|gemma) MODELS+=("$1") ;;
                    *) echo "Unknown model key: $1" >&2; exit 2 ;;
                esac
                shift
            done
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "${#MODELS[@]}" -eq 0 ]]; then
    echo "No models selected." >&2
    exit 2
fi

if [[ "${PREFLIGHT_ONLY}" -eq 0 && "${CONFIRM_MLLM:-0}" != "1" ]]; then
    echo "Refusing to run inference without explicit confirmation." >&2
    echo "Set CONFIRM_MLLM=1 to execute." >&2
    exit 2
fi

if [[ ! -f "${MANIFEST}" || ! -f "${LABELS}" ]]; then
    echo "Frozen MLLM manifest or labels are missing." >&2
    exit 1
fi

ACTUAL_SHA256="$(sha256sum "${MANIFEST}" | awk '{print $1}')"
if [[ "${ACTUAL_SHA256}" != "${MANIFEST_SHA256}" ]]; then
    echo "Manifest checksum mismatch: ${ACTUAL_SHA256}" >&2
    exit 1
fi

declare -A OUT_DIR=(
    [qwen]="outputs/mllm_qwen27b${OUT_SUFFIX}"
    [internvl]="outputs/mllm_internvl38b${OUT_SUFFIX}"
    [gemma]="outputs/mllm_gemma31b${OUT_SUFFIX}"
)
for model in "${MODELS[@]}"; do
    if [[ -e "${OUT_DIR[$model]}" ]]; then
        echo "Refusing to overwrite existing output: ${OUT_DIR[$model]}" >&2
        exit 1
    fi
done

nvidia-smi
GPU_PIDS="$(
    nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits |
        tr -d '\r' | sed '/^[[:space:]]*$/d'
)"
if [[ -n "${GPU_PIDS}" ]]; then
    echo "GPU is already in use by compute PID(s): ${GPU_PIDS}" >&2
    exit 1
fi
MANIFEST="${MANIFEST}" "${PYTHON}" - <<'PY'
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

manifest = [
    json.loads(line)
    for line in Path(os.environ["MANIFEST"]).read_text().splitlines()
    if line.strip()
]
labels = [
    json.loads(line)
    for line in Path(
        "configs/nutrition/camera_ready/labels_by_capture.jsonl"
    ).read_text().splitlines()
    if line.strip()
]
assert len(manifest) == 6340
assert len(labels) == 1585
assert Counter(row["prior"] for row in manifest) == {
    "no_prior": 1585,
    "menu_only": 1585,
    "volume_only": 1585,
    "menu_volume": 1585,
}
coverage = defaultdict(set)
for row in manifest:
    coverage[row["sample_id"]].add(row["prior"])
assert len(coverage) == 1585
assert all(len(priors) == 4 for priors in coverage.values())
print("Manifest preflight OK: 1,585 samples x 4 priors = 6,340 rows")
PY

if [[ "${PREFLIGHT_ONLY}" -eq 1 ]]; then
    echo "Preflight OK. Models: ${MODELS[*]}"
    exit 0
fi

RUN_ID="$(date +%Y%m%dT%H%M%S_JST)"
REPORT_DIR="outputs/mllm_logs/${RUN_ID}"
mkdir -p "${REPORT_DIR}"

run_postprocess() {
    local model="$1"
    local out="${OUT_DIR[$model]}"
    "${PYTHON}" "${PARSER}" \
        --raw "${out}/raw_outputs.jsonl" \
        --out "${out}/predictions.jsonl"
    "${PYTHON}" "${METRICS}" \
        --predictions "${out}/predictions.jsonl" \
        --labels "${LABELS}" \
        --out-dir "${out}/metrics_plate_uniform_fixed" \
        --consistency-axis plate --min-units 2 \
        --filter-condition fixed --filter-subset uniform_leftover
}

run_qwen() {
    local out="${OUT_DIR[qwen]}"
    "${PYTHON}" "${RUNNER}" \
        --manifest "${MANIFEST}" --out "${out}/raw_outputs.jsonl" \
        --model-id Qwen/Qwen3.5-27B --model-family Qwen --model-scale large \
        --backend auto --torch-dtype bf16 --quantization 4bit \
        --max-new-tokens 128 --max-retries 2 --temperature 0 \
        --trust-remote-code
    run_postprocess qwen
}

run_internvl() {
    local out="${OUT_DIR[internvl]}"
    # InternVL3.5-38B needs almost all of a 32 GB GPU; set MLLM_GPU_MAX_MEMORY for another GPU size.
    MLLM_GPU_MAX_MEMORY="${MLLM_GPU_MAX_MEMORY:-31GiB}" "${PYTHON}" "${RUNNER}" \
        --manifest "${MANIFEST}" --out "${out}/raw_outputs.jsonl" \
        --model-id OpenGVLab/InternVL3_5-38B-Instruct \
        --model-family InternVL --model-scale large --backend internvl_chat \
        --torch-dtype bf16 --quantization 4bit \
        --max-new-tokens 128 --max-retries 2 --temperature 0 \
        --trust-remote-code
    run_postprocess internvl
}

run_gemma() {
    local out="${OUT_DIR[gemma]}"
    "${PYTHON}" "${RUNNER}" \
        --manifest "${MANIFEST}" --out "${out}/raw_outputs.jsonl" \
        --model-id google/gemma-4-31B-it --model-family Gemma --model-scale large \
        --backend auto --torch-dtype bf16 --quantization 4bit \
        --max-new-tokens 128 --max-retries 2 --temperature 0 \
        --trust-remote-code \
        --quant-skip-modules model.vision_tower,model.embed_vision,lm_head
    run_postprocess gemma
}

for model in "${MODELS[@]}"; do
    echo "[$(date --iso-8601=seconds)] START ${model}" | tee -a "${REPORT_DIR}/batch.log"
    "run_${model}" 2>&1 | tee "${REPORT_DIR}/${model}.log"
    echo "[$(date --iso-8601=seconds)] DONE ${model}" | tee -a "${REPORT_DIR}/batch.log"
done

echo "Completed. Logs: ${REPORT_DIR}"

# mllm_zero_shot - scripts

This directory contains zero-shot MLLM helpers for zero-shot nutrition stability evaluation.

## Implemented

- `common.py`
  - Loads the crop manifest, nutrition GT, recipe/menu metadata, and optional scalar volume tables.
  - Maps noisy captures to their fixed physical-state GT via `*_noisy_noise_N -> *_fixed`.
  - Builds leakage-safe prompts for `no_prior`, `menu_only`, `volume_only`, and `menu_volume`.
- `build_manifest.py`
  - Writes `inference_manifest.jsonl` for MLLM inference.
  - Writes `labels.jsonl` separately for metrics, including `condition` and `gt_sample_id`.
  - Keeps `gt_mass_g` and `gt_kcal` out of the inference manifest.
- `build_volume_prior.py`
  - Converts the fixed-camera volume-map `index.csv` of `build_volume.py` into the scalar `Vbar` priors of the MLLM prompts.
  - Aggregates only `V_cm3` by `recipe_id,leftover` and never emits mass, calories, density, or leftover rate labels.
- `parse_predictions.py`
  - Parses raw MLLM JSONL outputs into `estimated_mass_g` and `estimated_kcal`.
- `run_hf_mllm_baseline.py`
  - Runs model-by-model Hugging Face MLLM baselines over `inference_manifest.jsonl`.
  - Supports Qwen/Gemma-style multimodal generation, LLaVA-OneVision, InternVL-style remote-code models, and MiniCPM chat-style models.
  - Uses deterministic JSON generation by default and writes raw outputs for parsing/metrics.
  - Defaults to the main-comparison quantization: 4bit NF4 with bf16 compute.
- `metrics.py`
  - Computes per-cell `CV_mass` / `CV_kcal` over either distinct plates or repeated captures.
  - Computes per-model/prior/condition `Mean_CV_mass` / `Mean_CV_kcal`.
  - Computes auxiliary `PMAE_mass` / `PMAE_kcal` when labels are available.

## Basic Flow

Build `no_prior` / `menu_only` manifests before volume is available. By default this script keeps the main subset (`uniform_leftover`) only: 600 fixed captures (25 recipes x 4 leftover levels x 6 plates). To cover the labelled fixed captures of the supervised settings, add `--subsets uniform_leftover,ingredient_only,ingredient_removed`, which gives 1,090 fixed captures (600 / 326 / 164). The crop manifest also contains 495 usable uniform noisy samples after reusing fixed GT; include them explicitly with `--conditions fixed,noisy`.

```bash
python benchmarks/mllm_zero_shot/scripts/build_manifest.py \
  --crops-root /data/crops \
  --gt configs/nutrition/camera_ready/gt_by_sample.jsonl \
  --recipe-map configs/nutrition/camera_ready/recipe_foodcode_map.json \
  --out-dir outputs/mllm_manifest \
  --conditions fixed \
  --subsets uniform_leftover \
  --priors no_prior,menu_only
```

For the fixed set of the supervised settings, use `--subsets uniform_leftover,ingredient_only,ingredient_removed`. For the fixed + noisy diagnostic manifest, combine that with `--conditions fixed,noisy`.

When scalar volume prior is available, first convert the `build_volume.py` outputs (`docs/volume_construction.md`) into the MLLM volume table. The table is keyed by `recipe_id`, `subset`, `leftover`, and `ingredient_state`, so `ingredient_only` / `ingredient_removed` do not collapse into the uniform `Vbar`. The source index may contain `mass_gt_g` and `implied_density_g_per_cm3`, but the converter emits only geometry-derived volume columns for the prompt.

```bash
python benchmarks/mllm_zero_shot/scripts/build_volume_prior.py \
  --volume-index /data/crops/_volume_maps/index.csv \
  --out outputs/mllm_example/volume_prior.jsonl \
  --format jsonl \
  --subsets uniform_leftover,ingredient_only,ingredient_removed \
  --min-plates 1

python benchmarks/mllm_zero_shot/scripts/build_manifest.py \
  --crops-root /data/crops \
  --gt configs/nutrition/camera_ready/gt_by_sample.jsonl \
  --recipe-map configs/nutrition/camera_ready/recipe_foodcode_map.json \
  --volume-table outputs/mllm_example/volume_prior.jsonl \
  --out-dir outputs/mllm_manifest \
  --conditions fixed,noisy \
  --subsets uniform_leftover,ingredient_only,ingredient_removed \
  --priors no_prior,menu_only,volume_only,menu_volume
```

### Frozen manifests

The commands above write a **draft** manifest under `outputs/<id>/`
(gitignored). The manifests used in the paper are frozen under `configs/mllm_manifests/`:

- `configs/mllm_manifests/manifest/`: Table 3 (all prompts; the menu prompts name the dish,
  its main ingredients and its seasonings). `menu_audit.json` lists the menu text per dish.
- `configs/mllm_manifests/manifest_menu_without_seasonings/`: the earlier manifest whose menu
  prompts omit seasonings; its predictions are used for the 164 ingredient-removal captures
  of the broad set (supplementary Sec. C). `volume_prior.jsonl` holds the scalar volume
  proxies used by both manifests.

Labels are kept out of the manifests; Table 3 is scored with
`configs/nutrition/camera_ready/labels_by_capture.jsonl`. A condition change means a new
manifest directory, never an in-place edit of a frozen one.

Run one model (the arguments of the paper runs are in `scripts/reproduce_table3.sh`):

```bash
python benchmarks/mllm_zero_shot/scripts/run_hf_mllm_baseline.py \
  --manifest configs/mllm_manifests/manifest/inference_manifest.jsonl \
  --out outputs/mllm_example/raw_outputs.jsonl \
  --model-id Qwen/Qwen3.5-4B \
  --model-family Qwen \
  --model-scale small \
  --backend auto \
  --torch-dtype bf16 \
  --quantization 4bit \
  --max-new-tokens 128 \
  --max-retries 2 \
  --trust-remote-code
```

Singleton OSS reference examples use the same manifest and metrics pipeline:

```bash
# LLaVA-OneVision reference
python benchmarks/mllm_zero_shot/scripts/run_hf_mllm_baseline.py \
  --manifest configs/mllm_manifests/manifest/inference_manifest.jsonl \
  --out outputs/mllm_example/raw_outputs_llava_onevision.jsonl \
  --model-id llava-hf/llava-onevision-qwen2-7b-ov-hf \
  --model-family LLaVA-OneVision \
  --model-scale singleton \
  --backend llava_onevision \
  --quantization 4bit

# MiniCPM reference
python benchmarks/mllm_zero_shot/scripts/run_hf_mllm_baseline.py \
  --manifest configs/mllm_manifests/manifest/inference_manifest.jsonl \
  --out outputs/mllm_example/raw_outputs_minicpm.jsonl \
  --model-id openbmb/MiniCPM-V-4_5 \
  --model-family MiniCPM \
  --model-scale singleton \
  --backend minicpm_chat \
  --quantization 4bit \
  --trust-remote-code
```

Parse raw MLLM outputs:

```bash
python benchmarks/mllm_zero_shot/scripts/parse_predictions.py \
  --raw outputs/mllm_example/raw_outputs.jsonl \
  --out outputs/mllm_example/predictions.jsonl
```

Compute fixed cross-plate metrics:

```bash
python benchmarks/mllm_zero_shot/scripts/metrics.py \
  --predictions outputs/mllm_example/predictions.jsonl \
  --labels configs/nutrition/camera_ready/labels_by_capture.jsonl \
  --out-dir outputs/mllm_example/metrics_plate \
  --consistency-axis plate \
  --min-units 2
```

Compute noisy repeated-capture diagnostics:

```bash
python benchmarks/mllm_zero_shot/scripts/metrics.py \
  --predictions outputs/mllm_example/predictions.jsonl \
  --labels configs/nutrition/camera_ready/labels_by_capture.jsonl \
  --out-dir outputs/mllm_example/metrics_capture \
  --consistency-axis capture \
  --min-units 2
```

## Quantization Policy

The main MLLM comparisons are run with one shared quantization condition: 4bit NF4 with bf16 compute. This keeps 30B-class models comparable and avoids VRAM fit/non-fit becoming an experimental confound. Non-4bit runs can be used as appendix or sanity checks, but they should not be mixed into the main table.

## File Contracts

### `inference_manifest.jsonl`

Contains model inputs and prompts. Evaluation grouping and GT labels stay in `labels.jsonl`:

```json
{
  "sample_id": "recipe_02_plate_a_uniform_050_fixed",
  "prior": "menu_only",
  "image_path": "/data/crops/...",
  "prompt": "..."
}
```

### Raw MLLM output JSONL

`parse_predictions.py` expects rows like:

```json
{
  "sample_id": "recipe_02_plate_a_uniform_050_fixed",
  "prior": "menu_only",
  "model_id": "Qwen/Qwen3.5-27B",
  "raw_text": "{\"total_mass_g\": 58.0, \"total_energy_kcal\": 55.0}"
}
```

### Metrics outputs

- `metrics_by_cell.jsonl`: CV per recipe x subset x leftover x ingredient_state x prior x model.
- `metrics_summary.jsonl`: Mean CV and auxiliary PMAE per model x prior.
- `metrics_meta.json`: join counts and invalid-cell handling settings.

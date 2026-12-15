# Benchmarks

Code for the three settings of the MPLFood benchmark protocol (paper Sec. 4).

| Setting | Directory | Paper | Runs |
|---|---|---|---|
| Zero-shot nutrition estimation with MLLMs | [`mllm_zero_shot/`](mllm_zero_shot/scripts/README.md) | Sec. 4.2, Table 3 | `scripts/reproduce_table3.sh` |
| Supervised nutrition estimation | [`nutrition_estimation/`](nutrition_estimation/scripts/README.md) | Sec. 4.3, Table 4 | `scripts/reproduce_table4.sh` |
| Supervised leftover-rate estimation | [`leftover_estimation/`](leftover_estimation/scripts/README.md) | Sec. 4.4, Table 5 | `scripts/reproduce_table5.sh` |

## Main entry points

| Task | File | Role |
|---|---|---|
| Nutrition estimation | `nutrition_estimation/scripts/train.py`, `eval.py` | RGB, RGB-D and $M_V$-fusion models (dish-level 5-fold CV) |
| | `train_literature.py`, `eval_literature.py` | Nutrition5k early fusion and the OmniFood8K adaptation |
| | `train_lopo.py` | leave-one-plate-out evaluation (supplementary Tables 6, 7) |
| | `build_volume.py`, `build_pseudo_depth.py` | volume-proxy maps $M_V$ and pseudo-depth maps |
| Leftover-rate estimation | `leftover_estimation/scripts/train.py`, `eval.py` | two-stream leftover-rate models |
| MLLMs | `mllm_zero_shot/scripts/run_hf_mllm_baseline.py` | zero-shot inference over a frozen manifest |
| | `parse_predictions.py`, `metrics.py` | parse the generated text; PMAE and cross-plate CV |
| | `build_manifest.py`, `build_volume_prior.py` | prompts and the scalar volume proxy $V$ |

The metrics are defined in [`../docs/metric_definitions.md`](../docs/metric_definitions.md), the volume proxy in
[`../docs/volume_construction.md`](../docs/volume_construction.md), and the plate-crop input in
[`../docs/input_image_policy.md`](../docs/input_image_policy.md). Some of these documents and the per-task READMEs are
in Japanese.

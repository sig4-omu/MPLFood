# Experiment configs

Each config holds the training and evaluation commands of one run in the paper, with all arguments. Configs and
result directories are named after the model.

```bash
python scripts/run_experiment.py configs/experiments/resnet50_mv_fusion.yaml --print   # show the commands
python scripts/run_experiment.py configs/experiments/resnet50_mv_fusion.yaml           # train, then evaluate
```

| Config | Runs | Results |
|---|---|---|
| `inceptionv3_rgb`, `resnet50_rgb`, `convnext_t_rgb`, `swin_t_rgb`, `nutrition5k_rgbd`, `resnet50_rgbd_fusion`, `swin_t_rgbd_fusion`, `omnifood8k_pseudo_depth`, `resnet50_mv_fusion`, `swin_t_mv_fusion` | the ten supervised nutrition-estimation models of Table 4 and supplementary Table 5 (`scripts/reproduce_table4.sh`) | `results/nutrition_estimation/<name>/` |
| `resnet50_same_plate`, `resnet50_cross_plate30`, `swin_t_same_plate`, `swin_t_cross_plate30` | the four leftover-rate models of Table 5 (`scripts/reproduce_table5.sh`) | `results/leftover_estimation/<name>/` |
| `mllm_zero_shot.yaml` | zero-shot MLLM inference of Table 3: a record of the conditions; the commands are in `scripts/reproduce_table3.sh` | `results/mllm_zero_shot/` |

The leave-one-plate-out evaluation (supplementary Tables 6 and 7) has no config; its arguments are in
`scripts/reproduce_lopo.sh`, and its results in `results/supplementary/lopo_swin/`.
A readable summary of all conditions is [`../../docs/EXPERIMENT_CONDITIONS.md`](../../docs/EXPERIMENT_CONDITIONS.md).

## Notes

All configs read the camera-ready labels in `configs/nutrition/camera_ready/`.

- Runs write to `outputs/<name>/` (git-ignored); the published results are under `results/`. Training refuses to
  start if the output directory exists.
- The crops path `/data/crops` is the mount point inside the Docker container. Outside the container, set
  `MPLFOOD_CROPS` to your crops directory; `scripts/run_experiment.py` substitutes it.
- Training is not deterministic (cuDNN), so a rerun differs slightly from the stored results.

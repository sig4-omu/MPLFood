# Experiment conditions

[Experiment configs](../configs/experiments/) define the training and evaluation commands.
Use `python scripts/run_experiment.py <config> --print` to inspect a supervised run.
The settings below include the code defaults used by those configs.

## Supervised nutrition estimation

Table 4 and supplementary Table 5 use the following settings.

| Setting | Value |
|---|---|
| Inputs | 384 × 384 plate crops, resized per model |
| Training data | Fixed-camera plate-variation captures of training dishes; ingredient-only captures whose ingredient appears in no test dish; empty-plate captures with zero targets |
| Labels | [gt_by_sample.jsonl](../configs/nutrition/camera_ready/gt_by_sample.jsonl) |
| Split | [Five dish-level folds](../configs/folds_5fold.json): 5 test dishes, 4 validation dishes, and 16 training dishes per fold |
| Evaluation | Fixed-camera plate variation, handheld plate variation, and ingredient removal on held-out dishes |
| Targets | Food mass, energy, fat, carbohydrate, and protein |
| Checkpoint | Lowest validation loss |
| Seed | 0; one run per experiment; cuDNN is not configured for deterministic execution |

The default trainer is [train.py](../benchmarks/nutrition_estimation/scripts/train.py).
Loss is the mean L1 error across the five targets, each normalized by its training-fold mean.
The optimizer is AdamW with learning rate 1e-4, weight decay 1e-4, and cosine annealing.
The prediction head has 512 units, ReLU activation, and dropout 0.3.

Config names below are relative to `configs/experiments/`. Results are in
`results/nutrition_estimation/<config stem>/`.

| Model | Config | RGB encoder | Additional input | Input size | Epochs | Batch size |
|---|---|---|---|---:|---:|---:|
| InceptionV3 | `inceptionv3_rgb.yaml` | InceptionV3, ImageNet-pretrained; auxiliary head disabled | — | 299 | 50 | 32 |
| ResNet-50 | `resnet50_rgb.yaml` | ResNet-50, ImageNet-pretrained | — | 224 | 50 | 32 |
| ConvNeXt-T | `convnext_t_rgb.yaml` | ConvNeXt-T, ImageNet-pretrained | — | 224 | 50 | 32 |
| Swin-T | `swin_t_rgb.yaml` | Swin-T, ImageNet-pretrained | — | 224 | 50 | 32 |
| Nutrition5k early fusion | `nutrition5k_rgbd.yaml` | InceptionV3, four-channel first convolution; depth weights initialized from the RGB mean | Measured depth, valid-pixel z-score, as the fourth channel | 299 | 50 | 32 |
| ResNet RGB-D fusion | `resnet50_rgbd_fusion.yaml` | ResNet-50 | Measured depth, per-image z-score; one-channel ResNet-18 trained from scratch | 224 | 50 | 32 |
| Swin-T RGB-D fusion | `swin_t_rgbd_fusion.yaml` | Swin-T | Measured depth; ResNet-18 trained from scratch | 224 | 50 | 32 |
| OmniFood8K adaptation | `omnifood8k_pseudo_depth.yaml` | Swin-B, ImageNet-22k-pretrained | Depth Anything V2 predicted depth; ConvNeXt-S, SSRA adapter, and FAFM fusion | 384 | 150 | 8 |
| ResNet $M_V$ fusion | `resnet50_mv_fusion.yaml` | ResNet-50 | Volume map, `log1p(M_V / 0.01)`; ResNet-18 trained from scratch | 224 | 50 | 32 |
| Swin-T $M_V$ fusion | `swin_t_mv_fusion.yaml` | Swin-T | Volume map, `log1p(M_V / 0.01)`; ResNet-18 trained from scratch | 224 | 50 | 32 |

### Literature methods

Both methods use [train_literature.py](../benchmarks/nutrition_estimation/scripts/train_literature.py).
Nutrition5k early fusion uses standard augmentation and cosine annealing to zero.

The OmniFood8K adaptation uses the upstream model with these settings:

| Setting | Value |
|---|---|
| Backbones | Swin-B and ConvNeXt-S, ImageNet-22k-pretrained, input 384 × 384 |
| Backbone optimizer | Adam, learning rate 1e-5, weight decay 1e-4 |
| Fusion optimizer | Adam, learning rate 1e-4, weight decay 1e-5 |
| Adapter and head optimizer | Adam, learning rate 1e-4, no weight decay |
| Head dropout | 0.1; 0.05 for one head |
| Schedule | Cosine annealing, `T_max=100`, minimum learning rate 2e-6, trained for 150 epochs; learning rate rises after epoch 100 |
| Loss weighting | Dynamic task weights, α = 0.3; inter-modal alignment weight 0.1 |
| Predicted depth | Per-image min-max normalization, repeated to three channels, then ImageNet normalization |
| Augmentation | None |
| Checkpoint | Lowest mean per-target relative L1 error on the four validation dishes |

The adaptation uses batch size 8 (upstream: 2) and normalizes each target's L1 loss by its
training-fold mean (upstream: batch sum). Fetch the pinned upstream code with
[scripts/fetch_literature_methods.sh](../scripts/fetch_literature_methods.sh).

Handheld evaluation of $M_V$-fusion models reuses the fixed-camera map for the same dish, plate,
and portion-size level. See [volume proxy](volume_construction.md).

## Leave-one-plate-out evaluation

Supplementary Tables 6 and 7 use [reproduce_lopo.sh](../scripts/reproduce_lopo.sh) and
[train_lopo.py](../benchmarks/nutrition_estimation/scripts/train_lopo.py).
Results are in [results/supplementary/lopo_swin/](../results/supplementary/lopo_swin/).

| Setting | Value |
|---|---|
| Models | Swin-T RGB and Swin-T $M_V$ fusion, with the settings above |
| Split | Each of six plates held out in turn, across the five dish-level folds; 60 training runs |
| Training and validation | All captures of the held-out plate excluded; four validation dishes per fold |
| Epochs / batch size / input size / seed | 50 / 32 / 224 / 0 |
| Test-time $M_V$ | Uses the held-out plate's empty-plate depth reference |
| PMAE | The 20 fixed-camera test captures of the held-out plate per fold |
| CV5 / CV6 | The 20 test image sets per fold, over the five training plates / all six plates |

[leak_report.json](../results/supplementary/lopo_swin/leak_report.json) records the held-out-plate exclusion.

## Supervised leftover-rate estimation

Table 5 uses [train.py](../benchmarks/leftover_estimation/scripts/train.py) with food-mass labels.
Results are in [results/leftover_estimation/](../results/leftover_estimation/).

| Model | Config | Cross-plate reference ratio |
|---|---|---:|
| ResNet-50, same-plate reference | `resnet50_same_plate.yaml` | 0.0 |
| ResNet-50, 30% cross-plate reference | `resnet50_cross_plate30.yaml` | 0.3 |
| Swin-T, same-plate reference | `swin_t_same_plate.yaml` | 0.0 |
| Swin-T, 30% cross-plate reference | `swin_t_cross_plate30.yaml` | 0.3 |

All models use a shared ImageNet-pretrained encoder for the two images, input size 224 × 224,
50 epochs, batch size 32, dropout 0.3, and seed 0. Optimization uses AdamW with learning rate 1e-4,
weight decay 1e-4, and cosine annealing. Loss is overall-rate L1 plus masked ingredient-rate L1
with weight α = 1.0. The dish-level folds use four validation dishes per fold.

## Zero-shot MLLM inference

Table 3 uses [mllm_zero_shot.yaml](../configs/experiments/mllm_zero_shot.yaml) and
[reproduce_table3.sh](../scripts/reproduce_table3.sh). Predictions are in
[results/mllm_zero_shot/](../results/mllm_zero_shot/).

| Setting | Value |
|---|---|
| Models | `Qwen/Qwen3.5-27B`, `OpenGVLab/InternVL3_5-38B-Instruct`, `google/gemma-4-31B-it` |
| Precision | Language model: 4-bit NF4; vision encoder: bf16 |
| Decoding | Temperature 0; maximum 128 new tokens; up to two retries for unparseable output |
| Input | One plate-cropped RGB image per prompt |
| Prompt conditions | RGB only, +Menu, +$V$, +Menu+$V$ |
| Inferences | 1,585 annotated captures × 4 conditions = 6,340 |
| Labels for scoring | [labels_by_capture.jsonl](../configs/nutrition/camera_ready/labels_by_capture.jsonl) |
| Scalar $V$ | Mean fixed-camera volume within the dish and food-state group, in cm³ with six significant digits (`{V:.6g}`) |

[The standard manifest](../configs/mllm_manifests/manifest/) contains the exact prompts. Menu cues
provide recipe information without weights, ratios, food codes, or nutrient values.
Ingredient-removal evaluation uses [the manifest without seasonings](../configs/mllm_manifests/manifest_menu_without_seasonings/):
its `known ingredients=` cue lists recipe ingredients without seasoning names. Generate those
predictions with `scripts/reproduce_table3.sh --without-seasonings`.
Both manifests contain 6,340 rows; [the results guide](../results/README.md) specifies which prediction
rows each table uses.
Handheld captures reuse the scalar $V$ of the matching fixed-camera group. Ingredient-removal
captures use the mean within their own group. See [metrics](metric_definitions.md) for evaluation.

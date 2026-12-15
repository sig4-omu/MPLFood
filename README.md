# MPLFood

Code, experiment configs, and result files for

> **MPLFood: A Benchmark for Cross-Plate Consistency in Japanese Food-Mass and Nutrition Estimation**
> Naoki Urushihara, Rikio Takao, Noriko Okabe, Yoshinari Tanaka, Katsufumi Inoue (Osaka Metropolitan University)
> ACM Multimedia Asia 2026 (MMAsia '26), Hanoi, Vietnam
> [Paper DOI](https://doi.org/10.1145/3862739.3863310)

MPLFood is an RGB-D dataset of 1,693 captures of 25 Japanese dishes. Each dish is captured at four portion-size
levels. At each level, the same food portion is transferred across six plates while food mass and ingredient
composition are held constant. This makes cross-plate consistency of mass and nutrition estimates directly
measurable. The benchmark protocol has three settings:

| Setting | Code | Paper | Reproduce |
|---|---|---|---|
| Zero-shot nutrition estimation with MLLMs | `benchmarks/mllm_zero_shot/` | Sec. 4.2, Table 3 | `scripts/reproduce_table3.sh` |
| Supervised nutrition estimation | `benchmarks/nutrition_estimation/` | Sec. 4.3, Table 4 | `scripts/reproduce_table4.sh` |
| Supervised leftover-rate estimation | `benchmarks/leftover_estimation/` | Sec. 4.4, Table 5 | `scripts/reproduce_table5.sh` |

## Checking the paper's numbers

Every number in Tables 3–5 of the paper and Tables 3–7 of the supplementary material can be recomputed from the
released outputs in `results/`. This needs no GPU, no dataset, and only the Python standard library:

```bash
python3 scripts/verify_paper_tables.py
```

[`results/README.md`](results/README.md) maps each table row to its experiment and explains how each column is
computed; it also lists the data behind Figure 3.

## Setup

Training and inference need an NVIDIA GPU. Checking the paper's numbers (above) needs only Python.

**Docker.** Requires the NVIDIA Container Toolkit. The image defaults to CUDA 12.8; the `Dockerfile` explains how
to build it for another CUDA version.

```bash
docker build -t mplfood .
```

Run the commands below in a container of this image with GPU access, the repository mounted at `/workspace` and
the extracted `MPLFood_crops.zip` at `/data/crops`. The MLLMs of Table 3 also need your Hugging Face token in
`HF_TOKEN`.

**pip.** Python 3.10. Install the PyTorch build for your CUDA version first, e.g. for CUDA 12.8:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Dataset

Download the archives from the [MPLFood dataset release](https://github.com/sig4-omu/MPLFood/releases/tag/dataset).

| Archive | Contents |
|---|---|
| `MPLFood_crops.zip` | the 384×384 plate crops used by all experiments, volume-proxy maps, and `annotations/` |
| `MPLFood_raw.zip` | the 1,693 captures at sensor resolution: RGB, raw and aligned depth, capture metadata, and `annotations/` |

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

All configs read the crops from `/data/crops`. With Docker, mount the extracted `MPLFood_crops` there
(`-v /path/to/MPLFood_crops:/data/crops`); without Docker, set `MPLFOOD_CROPS` to the extracted directory.
The raw captures (`MPLFood_raw/captures/`, one directory per capture grouped by subset) are needed only to rebuild the crops
and the volume-proxy maps (`preprocessing/`, `benchmarks/nutrition_estimation/scripts/build_volume.py`); mount them at
`/data/datasets` or set `MPLFOOD_RAW`.

The labels (food mass, energy, fat, carbohydrate, and protein per capture) are also in this repository,
in `configs/nutrition/camera_ready/`. Nutrient values come from the Standard Tables of Food Composition in Japan 2020
(Eighth Revised Edition); [`configs/nutrition/recipes.md`](configs/nutrition/recipes.md) lists the dish and source
recipe of each `recipe_id`, and [`configs/nutrition/FOOD_CODES.md`](configs/nutrition/FOOD_CODES.md) the food code
of every dish and ingredient. [`docs/DATA_NOTES.md`](docs/DATA_NOTES.md) gives details of the labels and known
issues in the released data.

## Reproducing the experiments

Each run of the paper has a config in [`configs/experiments/`](configs/experiments/README.md) with its exact
training and evaluation commands. Outputs go to `outputs/<name>/`; a run refuses to overwrite an existing directory.

```bash
python scripts/run_experiment.py configs/experiments/resnet50_mv_fusion.yaml --print   # show the commands
python scripts/run_experiment.py configs/experiments/resnet50_mv_fusion.yaml           # train and evaluate one model
bash scripts/reproduce_table4.sh                                            # all ten models of Table 4
bash scripts/reproduce_table5.sh                                            # the four models of Table 5
CONFIRM_MLLM=1 bash scripts/reproduce_table3.sh                             # MLLM inference of Table 3
CONFIRM_LOPO=1 bash scripts/reproduce_lopo.sh                               # supplementary Tables 6 and 7
```


- **OmniFood8K adaptation** (`omnifood8k_pseudo_depth`): run `bash scripts/fetch_literature_methods.sh
  --with-omni-weights` first. It fetches the upstream code at the commit used for the paper and its backbone
  weights; the OmniFood8K repository has no license file, so its code is imported from that checkout and not
  redistributed here. This model also needs pseudo-depth maps
  (`benchmarks/nutrition_estimation/scripts/build_pseudo_depth.py`).
- **MLLMs** (Table 3): the models are loaded from Hugging Face with 4-bit quantization; the paper's runs used
  one GPU with 32 GB of memory. `HF_TOKEN` is needed for gated models.
- Training is not deterministic (cuDNN), so reruns differ slightly from the stored results.

[`docs/EXPERIMENT_CONDITIONS.md`](docs/EXPERIMENT_CONDITIONS.md) lists the conditions of every experiment.

## Repository layout

```
benchmarks/     training, evaluation and inference code for the three settings
configs/        experiment configs, dish-level 5-fold split, labels, MLLM inference manifests
scripts/        verify_paper_tables.py, run_experiment.py, reproduce_*.sh
analysis/       Figure 3 and supplementary-table scripts
preprocessing/  plate detection and plate-crop generation
models/         notes on the preprocessing models (weights not included)
docs/           experiment conditions, metric definitions, volume proxy, data notes
results/        outputs behind every table and figure of the paper (no checkpoints)
```

Some documents and code comments are in Japanese.

## Citation

```bibtex
@inproceedings{urushihara2026mplfood,
  title     = {{MPLFood}: A Benchmark for Cross-Plate Consistency in Japanese Food-Mass and Nutrition Estimation},
  author    = {Urushihara, Naoki and Takao, Rikio and Okabe, Noriko and Tanaka, Yoshinari and Inoue, Katsufumi},
  booktitle = {Proceedings of the ACM Multimedia Asia Conference (MMAsia '26)},
  year      = {2026},
  address   = {Hanoi, Vietnam},
  publisher = {ACM},
  doi       = {10.1145/3862739.3863310},
  numpages  = {7},
}
```

## License

The original code and MPLFood dataset are licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE).
Please cite the paper when using MPLFood. Third-party software and model weights retain their own licenses.

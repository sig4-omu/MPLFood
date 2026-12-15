# Documentation

| Document | Contents |
|---|---|
| [Dataset scope](dataset_scope.md) | Capture layout, subsets, and counts |
| [Data notes](DATA_NOTES.md) | Label construction and known data issues |
| [Image inputs](input_image_policy.md) | Plate crops and physical scale |
| [Experiment conditions](EXPERIMENT_CONDITIONS.md) | Models, splits, and training and inference settings |
| [Metrics](metric_definitions.md) | Error, consistency, and quantity-response metrics |
| [Volume proxy](volume_construction.md) | Volume maps, scalar priors, and handheld inputs |
| [Volume implementation](volume_proxy_supplementary.md) | Segmentation, alignment, and volume calculation |

Use [the repository README](../README.md) to run experiments and [the results guide](../results/README.md)
to reproduce the paper tables. A dish is identified by `recipe_id`; fixed-camera and handheld captures
use the values `fixed` and `noisy`, respectively.

# third_party (git-ignored)

Upstream repositories used by the literature baselines. They are fetched at pinned commits by
`scripts/fetch_literature_methods.sh` and are not redistributed here (OmniFood8K has no license file).

- OmniFood8K-food: imported at run time by `benchmarks/nutrition_estimation/scripts/literature_models.py` for the
  OmniFood8K adaptation (`omnifood8k_pseudo_depth`); its backbone weights go in `third_party/OmniFood8K-food/pth/`.
- Depth-Anything-V2: reference for the predicted depth used by `omnifood8k_pseudo_depth`.

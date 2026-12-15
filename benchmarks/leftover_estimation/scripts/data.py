"""Leftover-rate estimation pair Dataset.

Wraps the ``pairs.PairRecord`` list (built by ``pairs.build_fold_pairs``) in a
torch ``Dataset`` that yields a **pre/post pair** per item, for the two-stream
leftover-rate regressor.

Design choices (see ``pairs.py``):

* **Variable-K ingredient head via padding + mask.** ``ingredient_rates`` (length
  K, recipe-dependent) is zero-padded to ``k_max`` and accompanied by a 0/1
  ``ing_mask`` so the loss/metric only count the recipe's real ingredients.
* **Independent augmentation for pre and post.** pre and post are separate
  captures, so each gets its own random hflip / ColorJitter. Within a single
  image the RGB and the second stream (depth / V) are augmented **jointly** so
  geometry stays aligned.
* **Modality-agnostic second stream** (mirrors nutrition estimation ``data.py``):
    - ``rgb``  -> second is a 1-d placeholder (ignored by the model)
    - ``rgbd`` -> per-image z-scored RealSense depth
    - ``rgbv`` -> fixed-derived volume map, ``log1p(V / V_LOG_SCALE)``; for both
      pre and post, ``noisy`` would reuse the corresponding ``fixed`` V (here
      train/test are fixed, but the rule is kept for the noisy appendix).
* **post-only baseline** is a model-side switch (the model ignores ``pre_*``);
  the Dataset always provides both streams so one loader serves every variant.
"""
from __future__ import annotations

# Reuse the same fixed V scale as nutrition estimation so volume magnitude is comparable.
V_LOG_SCALE = 0.01

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def max_k(records) -> int:
    """Largest ingredient count over a record list (for head dim / padding)."""
    return max((len(r.ingredients) for r in records), default=0)


def make_pair_dataset(records, img_size: int, train: bool, modality: str = "rgb",
                      k_max: int | None = None, volume_dir=None, depth_dir=None):
    """Build a torch Dataset of pre/post pairs.

    Each item is::

        (pre_rgb[3,H,W], pre_second[C,H,W],
         post_rgb[3,H,W], post_second[C,H,W],
         total[1], ing[k_max], ing_mask[k_max], post_sid)

    where ``C`` is 1 for ``rgbd``/``rgbv`` and the second tensors are 1-d
    placeholders for ``rgb``. ``k_max`` defaults to the records' own max K.
    """
    import random as _random
    import re as _re
    from pathlib import Path as _Path

    import numpy as _np
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image
    from torchvision import transforms

    if k_max is None:
        k_max = max_k(records)
    want_depth = modality == "rgbd"
    want_vol = modality == "rgbv"
    want_second = want_depth or want_vol
    color_jitter = transforms.ColorJitter(0.2, 0.2, 0.2, 0.02) if train else None
    vol_root = _Path(volume_dir) if volume_dir else None
    depth_root = _Path(depth_dir) if depth_dir else None

    def _resize1(t):
        return torch.nn.functional.interpolate(
            t[None, None], size=(img_size, img_size), mode="nearest")[0]

    def _depth_path(sid, depth_path):
        if depth_root is not None:
            return depth_root / f"{sid}.npy"
        return depth_path

    def _load_depth(path) -> "torch.Tensor":
        if not _Path(path).exists():
            return torch.zeros(1, img_size, img_size)
        d = _np.load(path).astype("float32")
        t = _resize1(torch.from_numpy(d))
        valid = t > 0
        if valid.any():
            v = t[valid]
            t = (t - v.mean()) / (v.std() + 1e-6)
            t[~valid] = 0.0
        return t

    def _load_volume(sid) -> "torch.Tensor":
        if vol_root is None:
            return torch.zeros(1, img_size, img_size)
        vid = _re.sub(r"_noisy(_noise_\d+)?$", "_fixed", sid)  # noisy -> fixed V
        p = vol_root / f"{vid}.npy"
        if not p.exists():
            return torch.zeros(1, img_size, img_size)
        v = _np.load(p).astype("float32")
        t = _resize1(torch.from_numpy(v)).clamp(min=0.0)
        return torch.log1p(t / V_LOG_SCALE)

    def _load_side(rgb_path, sid, depth_path):
        """Load one image's (rgb, second) with its own independent augmentation."""
        rgb = Image.open(rgb_path).convert("RGB")
        rgb = TF.resize(rgb, [img_size, img_size])
        if want_depth:
            second = _load_depth(_depth_path(sid, depth_path))
        elif want_vol:
            second = _load_volume(sid)
        else:
            second = torch.zeros(1)

        if train:
            if _random.random() < 0.5:          # joint hflip (rgb + second)
                rgb = TF.hflip(rgb)
                if want_second:
                    second = TF.hflip(second)
            rgb = color_jitter(rgb)             # RGB-only

        rgb = TF.to_tensor(rgb)
        rgb = TF.normalize(rgb, _IMAGENET_MEAN, _IMAGENET_STD)
        return rgb, second

    class _PairDS(torch.utils.data.Dataset):
        def __init__(self, recs):
            self.recs = list(recs)

        def __len__(self):
            return len(self.recs)

        def __getitem__(self, i):
            r = self.recs[i]
            pre_rgb, pre_second = _load_side(r.pre_rgb, r.pre_sid, r.pre_depth)
            post_rgb, post_second = _load_side(r.post_rgb, r.post_sid, r.post_depth)

            total = torch.tensor([r.total_rate], dtype=torch.float32)
            ing = torch.zeros(k_max, dtype=torch.float32)
            mask = torch.zeros(k_max, dtype=torch.float32)
            kk = len(r.ingredient_rates)
            ing[:kk] = torch.from_numpy(r.ingredient_rates)
            mask[:kk] = 1.0
            return (pre_rgb, pre_second, post_rgb, post_second,
                    total, ing, mask, r.post_sid)

    return _PairDS(records)

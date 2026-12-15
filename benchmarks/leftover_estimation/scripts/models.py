"""Leftover-rate estimation two-stream pre/post leftover-rate regressor.

Baseline architecture::

    pre_image  -> encoder -> f_pre
    post_image -> encoder -> f_post
    [f_pre, f_post, f_pre - f_post] -> head -> (total_rate, ingredient_rates)

* The two image encoders **share weights** by default (same food domain); set
  ``share_encoder=False`` to untie them.
* Outputs are squashed with sigmoid into ``[0, 1]`` (leftover-rate range).
* ``ingredient`` head emits ``k_max`` slots; the loss/metric mask out padding so
  it handles the recipe-dependent K (see ``data.py``).
* **post-only baseline**: ``use_pre=False`` drops the reference stream and feeds
  ``f_post`` alone to the head (appendix control for "is the pre reference
  needed?").
* **Second stream (volume-proxy map / RGB-D, not in the paper)**: when ``in2_chans>0`` each side
  also encodes its depth / volume map with a small separate encoder; the per-
  side feature becomes ``[enc_rgb(img), enc_2nd(second)]``. The default main
  table is RGB-only (``modality='rgb'`` -> ``in2_chans=0``).

The backbone factory mirrors nutrition estimation ``models.py`` (resnet / swin) so the two
benchmarks stay comparable.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

# backbone name -> (constructor, default-weights enum attr, feature dim)
_BACKBONES = {
    "resnet18": (models.resnet18, "ResNet18_Weights", 512),
    "resnet50": (models.resnet50, "ResNet50_Weights", 2048),
    "convnext_tiny": (models.convnext_tiny, "ConvNeXt_Tiny_Weights", 768),
    "swin_t": (models.swin_t, "Swin_T_Weights", 768),
}


def _strip_head(name: str, net: nn.Module) -> tuple[nn.Module, int]:
    feat_dim = _BACKBONES[name][2]
    if name.startswith("resnet"):
        net.fc = nn.Identity()
    elif name.startswith("convnext"):
        net.classifier[2] = nn.Identity()
    elif name.startswith("swin"):
        net.head = nn.Identity()
    else:  # pragma: no cover
        raise ValueError(name)
    return net, feat_dim


def _make_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    ctor, weights_attr, _ = _BACKBONES[name]
    weights = getattr(models, weights_attr).DEFAULT if pretrained else None
    return _strip_head(name, ctor(weights=weights))


class _SmallCNN(nn.Module):
    """Lightweight single-channel encoder for the depth / volume second stream."""

    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 7, 2, 3), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, out_dim, 3, 2, 1), nn.BatchNorm2d(out_dim), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x)


class LeftoverRegressor(nn.Module):
    """Two-stream pre/post leftover-rate regressor."""

    def __init__(
        self,
        k_max: int,
        backbone: str = "resnet50",
        pretrained: bool = True,
        dropout: float = 0.3,
        share_encoder: bool = True,
        use_pre: bool = True,
        in2_chans: int = 0,
        second_dim: int = 256,
    ):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}; choose {list(_BACKBONES)}")
        self.use_pre = use_pre
        self.use_second = in2_chans > 0
        self.share_encoder = share_encoder

        self.enc_rgb, rgb_dim = _make_backbone(backbone, pretrained)
        self.enc_rgb_post = self.enc_rgb if share_encoder else _make_backbone(backbone, pretrained)[0]

        side_dim = rgb_dim
        if self.use_second:
            self.enc2 = _SmallCNN(second_dim)
            self.enc2_post = self.enc2 if share_encoder else _SmallCNN(second_dim)
            side_dim += second_dim

        # [f_pre, f_post, f_pre - f_post] (3x) or [f_post] (post-only)
        trunk_in = side_dim * 3 if use_pre else side_dim
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, 512), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.head_total = nn.Linear(512, 1)
        self.head_ing = nn.Linear(512, k_max)

    @staticmethod
    def _flat(f):
        return torch.flatten(f, 1) if f.ndim > 2 else f

    def _encode(self, rgb, second, *, post: bool):
        enc_rgb = self.enc_rgb_post if post else self.enc_rgb
        f = self._flat(enc_rgb(rgb))
        if self.use_second:
            enc2 = self.enc2_post if post else self.enc2
            f = torch.cat([f, self._flat(enc2(second))], dim=1)
        return f

    def forward(self, pre_rgb, pre_second, post_rgb, post_second):
        f_post = self._encode(post_rgb, post_second, post=True)
        if self.use_pre:
            f_pre = self._encode(pre_rgb, pre_second, post=False)
            feat = torch.cat([f_pre, f_post, f_pre - f_post], dim=1)
        else:
            feat = f_post
        h = self.trunk(feat)
        total = torch.sigmoid(self.head_total(h))      # (B, 1)
        ing = torch.sigmoid(self.head_ing(h))          # (B, k_max)
        return total, ing


def build_model(
    k_max: int,
    *,
    modality: str = "rgb",
    backbone: str = "resnet50",
    pretrained: bool = True,
    dropout: float = 0.3,
    share_encoder: bool = True,
    use_pre: bool = True,
) -> LeftoverRegressor:
    """Factory. ``modality`` rgb -> RGB-only two-stream (main table);
    rgbd/rgbv -> add the depth/volume second stream (not in the paper)."""
    in2 = 0 if modality == "rgb" else 1
    return LeftoverRegressor(
        k_max, backbone=backbone, pretrained=pretrained, dropout=dropout,
        share_encoder=share_encoder, use_pre=use_pre, in2_chans=in2,
    )

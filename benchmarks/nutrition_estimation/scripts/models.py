"""Supervised nutrition estimation model factory.

A small, extensible wrapper: a torchvision backbone feature extractor + a
regression head producing the 5 nutrition targets. The first baseline is
ResNet-50 (RGB-only); the factory is structured so other RGB backbones
(InceptionV3 / ConvNeXt / Swin) and later RGB-D variants (``in_chans>3``) can
reuse the same head and training loop.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from data import N_TARGETS

# backbone name -> (constructor, default-weights enum attr, feature dim)
# RGB-only baselines: inception_v3 / resnet50 /
# convnext_tiny / swin_t. inception_v3 expects 299x299 input.
_BACKBONES = {
    "inception_v3": (models.inception_v3, "Inception_V3_Weights", 2048),
    "resnet50": (models.resnet50, "ResNet50_Weights", 2048),
    "resnet18": (models.resnet18, "ResNet18_Weights", 512),
    "convnext_tiny": (models.convnext_tiny, "ConvNeXt_Tiny_Weights", 768),
    "swin_t": (models.swin_t, "Swin_T_Weights", 768),
}


def _strip_head(backbone_name: str, net: nn.Module) -> tuple[nn.Module, int]:
    """Replace the classifier with Identity and return (net, feature_dim)."""
    feat_dim = _BACKBONES[backbone_name][2]
    if backbone_name == "inception_v3":
        net.fc = nn.Identity()  # 2048-d pooled features
    elif backbone_name.startswith("resnet"):
        net.fc = nn.Identity()
    elif backbone_name.startswith("convnext"):
        net.classifier[2] = nn.Identity()
    elif backbone_name.startswith("swin"):
        net.head = nn.Identity()
    else:  # pragma: no cover - guarded by factory
        raise ValueError(backbone_name)
    return net, feat_dim


class NutritionRegressor(nn.Module):
    """Backbone features -> MLP head -> 5 nutrition targets.

    Predicts in a *standardized* target space; the training loop holds the
    per-target mean/std and de-standardizes for metrics.
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        dropout: float = 0.3,
        in_chans: int = 3,
    ):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}; choose {list(_BACKBONES)}")
        ctor, weights_attr, _ = _BACKBONES[backbone]
        weights = getattr(models, weights_attr).DEFAULT if pretrained else None
        if backbone == "inception_v3":
            # aux_logits=True is required to load the pretrained weights; disable
            # the aux branch afterwards so forward() returns a single tensor.
            net = ctor(weights=weights, aux_logits=True, init_weights=not pretrained)
            net.aux_logits = False
            net.AuxLogits = None
            net.transform_input = False
        else:
            net = ctor(weights=weights)

        if in_chans != 3:
            net = _inflate_input(backbone, net, in_chans)

        self.in_chans = in_chans
        self.backbone, feat_dim = _strip_head(backbone, net)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, N_TARGETS),
        )

    def forward(self, rgb, depth=None):
        x = rgb
        if self.in_chans > 3:
            if depth is None or depth.ndim != 4:
                raise ValueError("inflated early-fusion model requires a depth tensor")
            needed = self.in_chans - 3
            if depth.shape[1] == 1 and needed > 1:
                depth = depth.repeat(1, needed, 1, 1)
            x = torch.cat([rgb, depth[:, :needed]], dim=1)
        f = self.backbone(x)
        if f.ndim > 2:
            f = torch.flatten(f, 1)
        return self.head(f)


class _SmallDepthCNN(nn.Module):
    """Lightweight depth encoder (Nutrition5k-original style)."""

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


class RGBDRegressor(nn.Module):
    """Two-stream RGB + depth fusion -> MLP head -> 5 nutrition targets.

    depth_backbone:
      * ``resnet18``  -> simple RGB-D CNN fusion (ResNet-18 depth encoder)
      * ``smallcnn``  -> Nutrition5k-original-style light depth encoder
    The RGB stream reuses the same torchvision backbones as the RGB-only model.
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        depth_backbone: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        # RGB stream
        ctor, weights_attr, rgb_dim = _BACKBONES[backbone]
        weights = getattr(models, weights_attr).DEFAULT if pretrained else None
        rgb_net = ctor(weights=weights)
        self.rgb_backbone, rgb_dim = _strip_head(backbone, rgb_net)

        # Depth stream (single channel)
        if depth_backbone == "resnet18":
            d_net = models.resnet18(weights=None)
            d_net = _inflate_input("resnet18", d_net, 1)
            self.depth_backbone, depth_dim = _strip_head("resnet18", d_net)
        elif depth_backbone == "smallcnn":
            self.depth_backbone = _SmallDepthCNN(256)
            depth_dim = 256
        else:
            raise ValueError(f"unknown depth_backbone {depth_backbone!r}")

        self.head = nn.Sequential(
            nn.Linear(rgb_dim + depth_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, N_TARGETS),
        )

    def forward(self, rgb, depth):
        fr = self.rgb_backbone(rgb)
        if fr.ndim > 2:
            fr = torch.flatten(fr, 1)
        fd = self.depth_backbone(depth)
        if fd.ndim > 2:
            fd = torch.flatten(fd, 1)
        return self.head(torch.cat([fr, fd], dim=1))


def _inflate_input(backbone: str, net: nn.Module, in_chans: int) -> nn.Module:
    """Expand the first conv to ``in_chans`` (for later RGB-D variants)."""
    if backbone.startswith("resnet"):
        owner, attr = net, "conv1"
        old = owner.conv1
    elif backbone == "inception_v3":
        owner, attr = net.Conv2d_1a_3x3, "conv"
        old = owner.conv
    else:
        raise NotImplementedError(f"in_chans!=3 not wired for {backbone} yet")

    if isinstance(old, nn.Conv2d):
        new = nn.Conv2d(in_chans, old.out_channels, old.kernel_size,
                        old.stride, old.padding, bias=old.bias is not None)
        with torch.no_grad():
            if in_chans == 3:
                new.weight.copy_(old.weight)
            elif in_chans < 3:
                # collapse the RGB filters by averaging into each new channel
                avg = old.weight.mean(dim=1, keepdim=True)
                new.weight.copy_(avg.repeat(1, in_chans, 1, 1))
            else:  # in_chans > 3
                new.weight[:, :3] = old.weight
                # Mean initialization preserves the pretrained response scale
                # better than copying one arbitrary RGB channel.
                avg = old.weight.mean(dim=1, keepdim=True)
                new.weight[:, 3:] = avg.repeat(1, in_chans - 3, 1, 1)
        setattr(owner, attr, new)
        return net
    raise TypeError(f"first layer for {backbone} is not Conv2d")


def build_model(model_type: str, backbone: str, pretrained: bool, dropout: float,
                depth_backbone: str = "resnet18", in_chans: int = 3):
    """Factory: 'rgb', 'rgbd', or 'rgbv' ($M_V$ fusion, RGB+V).

    'rgbv' reuses the two-stream RGBDRegressor with the fixed-derived volume map
    in the second (1-channel) stream instead of raw depth.
    """
    if model_type == "rgb":
        return NutritionRegressor(backbone, pretrained, dropout, in_chans)
    if model_type in ("rgbd", "rgbv"):
        return RGBDRegressor(backbone, depth_backbone, pretrained, dropout)
    raise ValueError(f"unknown model_type {model_type!r}; choose rgb/rgbd/rgbv")

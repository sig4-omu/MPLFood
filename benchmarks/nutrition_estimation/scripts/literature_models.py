"""Independent literature adaptations for nutrition estimation.

These models deliberately do not replace the models in ``models.py``.  They are used only by ``train_literature.py`` and
``eval_literature.py``.

* ``nutrition5k_early_fusion``: paper-based raw-depth fourth-channel fusion.
* ``omnifood8k_official``: runtime adapter around a pinned external checkout;
  no OmniFood8K source is vendored because its repository has no license file.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import N_TARGETS
from models import NutritionRegressor


class Nutrition5kEarlyFusion(nn.Module):
    """RGB plus raw depth as a fourth input channel.

    Nutrition5k did not release model-training code.  This implementation
    follows the paper's early-fusion input design while using torchvision
    InceptionV3, the closest reproducible public backbone in this benchmark.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.model = NutritionRegressor(
            backbone="inception_v3",
            pretrained=pretrained,
            dropout=dropout,
            in_chans=4,
        )

    def forward(self, rgb, depth):
        return self.model(rgb, depth)


class OmniFood8KOfficialAdapter(nn.Module):
    """Use the authors' Swin/ConvNeXt/FAFM/MPH modules from a pinned checkout."""

    def __init__(
        self,
        upstream_dir: str,
        swin_weights: str | None = None,
        convnext_weights: str | None = None,
    ):
        super().__init__()
        root = Path(upstream_dir).resolve()
        required = (
            root / "model/myswinb.py",
            root / "model/dual_swin_convnext.py",
            root / "modules/adapter.py",
            root / "modules/fusion.py",
        )
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "OmniFood8K checkout is incomplete; run fetch_literature_methods.sh: "
                + ", ".join(missing))
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        SwinTransformer = importlib.import_module(
            "model.myswinb").SwinTransformer
        convnext_small = importlib.import_module(
            "model.convnext1").convnext_small
        FusionNet = importlib.import_module(
            "model.dual_swin_convnext").FusionNet_3Branch_UNet_FFT
        DepthAdapter = importlib.import_module(
            "modules.adapter").DepthAdapterV4
        PredictionHead = importlib.import_module(
            "modules.fusion").FeatureFusionNetwork222_Mask

        self.rgb_backbone = SwinTransformer()
        self.depth_backbone = convnext_small(pretrained=False, in_22k=False)
        self.depth_adapter = DepthAdapter(in_ch=3, base_ch=32)
        self.fusion = FusionNet()
        self.heads = nn.ModuleList([
            PredictionHead(dropout=0.05 if i == 3 else 0.1)
            for i in range(N_TARGETS)
        ])

        self._load_backbone(self.rgb_backbone, swin_weights, "Swin")
        self._load_backbone(self.depth_backbone, convnext_weights, "ConvNeXt")

    @staticmethod
    def _load_backbone(module, path, label):
        if not path:
            raise ValueError(f"{label} pretrained weight path is required")
        weight_path = Path(path)
        if not weight_path.exists():
            raise FileNotFoundError(f"{label} weights not found: {weight_path}")
        checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model", checkpoint)
        incompat = module.load_state_dict(state, strict=False)
        print(
            f"[OmniFood8K] loaded {label}: {weight_path} "
            f"(missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)})")

    def forward(self, rgb, depth, return_aux: bool = False):
        depth3 = depth.repeat(1, 3, 1, 1) if depth.shape[1] == 1 else depth
        rgb_features = self.rgb_backbone(rgb)
        depth_features = self.depth_backbone(self.depth_adapter(depth3))
        fused = self.fusion(
            list(rgb_features[1:5]),
            list(depth_features[:4]),
        )
        outputs = [head(*fused).reshape(rgb.shape[0]) for head in self.heads]
        # Official output order is kcal, mass, fat, carbohydrate, protein.
        ordered = torch.stack(
            [outputs[1], outputs[0], outputs[2], outputs[3], outputs[4]], dim=1)
        if return_aux:
            return ordered, fused[0]
        return ordered


def omni_alignment_loss(cat_feature: torch.Tensor, temperature: float = 0.1):
    channels = cat_feature.shape[1] // 2
    rgb = F.normalize(cat_feature[:, :channels].flatten(2).mean(2), dim=1)
    depth = F.normalize(cat_feature[:, channels:].flatten(2).mean(2), dim=1)
    logits = rgb @ depth.t() / temperature
    labels = torch.arange(rgb.shape[0], device=rgb.device)
    return F.cross_entropy(logits, labels)


def build_literature_model(method: str, **kwargs):
    if method == "nutrition5k_early_fusion":
        return Nutrition5kEarlyFusion(
            pretrained=kwargs.get("pretrained", True),
            dropout=kwargs.get("dropout", 0.3),
        )
    if method == "omnifood8k_official":
        return OmniFood8KOfficialAdapter(
            upstream_dir=kwargs["upstream_dir"],
            swin_weights=kwargs.get("swin_weights"),
            convnext_weights=kwargs.get("convnext_weights"),
        )
    raise ValueError(f"unknown literature method: {method}")

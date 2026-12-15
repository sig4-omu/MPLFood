"""Binary food/background segmentation (ONNX) for the volume-proxy construction.

Wraps `models/food_seg/food_seg.onnx` (binary food/background segmenter). Runs on the
**original** color image (pre-crop) and returns a per-pixel food probability map
at the image's native resolution, used as a soft food weight when integrating
the empty-plate-diff volume (see docs/volume_construction.md).

CPU onnxruntime is used (one-off mask generation; avoids CUDA matching).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]  # scripts -> nutrition_estimation -> benchmarks -> repo
DEFAULT_DIR = REPO / "models/food_seg"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class FoodSegmenter:
    """ONNX binary food/background segmenter -> food probability map."""

    def __init__(self, model_dir: Path = DEFAULT_DIR, providers=None):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text())
        self.input_size = tuple(cfg["input_size"])  # (H, W)
        self.mean = np.array(cfg["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(cfg["std"], dtype=np.float32).reshape(3, 1, 1)
        self.sess = ort.InferenceSession(
            str(model_dir / "food_seg.onnx"),
            providers=providers or ["CPUExecutionProvider"],
        )
        self.inp = self.sess.get_inputs()[0].name

    def prob(self, image) -> np.ndarray:
        """Food probability map at the input image's native HxW (float32 [0,1]).

        ``image`` is a HxWx3 uint8 RGB array or a PIL image.
        """
        from PIL import Image

        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        image = image.convert("RGB")
        w0, h0 = image.size
        ih, iw = self.input_size
        resized = image.resize((iw, ih), Image.BILINEAR)
        x = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        x = (x - self.mean) / self.std
        logits = self.sess.run(None, {self.inp: x[None]})[0]  # (1,1,ih,iw) or (1,2,..)
        logits = np.asarray(logits)[0]
        if logits.shape[0] == 1:
            prob = _sigmoid(logits[0])
        else:  # 2-class softmax -> food channel (label 1)
            e = np.exp(logits - logits.max(axis=0, keepdims=True))
            prob = (e / e.sum(axis=0, keepdims=True))[1]
        # resize prob back to the original image size
        prob_img = Image.fromarray((prob * 255).astype(np.uint8)).resize(
            (w0, h0), Image.BILINEAR
        )
        return np.asarray(prob_img, dtype=np.float32) / 255.0

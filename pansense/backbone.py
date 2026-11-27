"""Frozen DINOv2 backbone + the student segmenter, shared by feature extraction and the demo."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """Center-crop to square, resize, ImageNet-normalise. Returns (3, size, size) float32."""
    h, w = img_bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = img_bgr[y0:y0 + s, x0:x0 + s]
    rgb = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD).transpose(2, 0, 1).copy()


def center_crop_box(h: int, w: int):
    s = min(h, w)
    return (h - s) // 2, (w - s) // 2, s


class DinoBackbone(torch.nn.Module):
    """Returns CLS token (B, D) and patch tokens as a grid (B, g, g, D)."""

    def __init__(self, name: str = "facebook/dinov2-small"):
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(name)
        self.model.eval()
        self.patch = self.model.config.patch_size
        self.dim = self.model.config.hidden_size

    def forward(self, x: torch.Tensor):
        tokens = self.model(pixel_values=x).last_hidden_state  # (B, 1 + g*g, D)
        g = x.shape[-1] // self.patch
        cls = tokens[:, 0]
        patches = tokens[:, 1:1 + g * g].reshape(x.shape[0], g, g, -1)
        return cls, patches


class FoodMasker:
    """Wraps the YOLO-seg student. Gives a binary 'food' mask for a frame (any ingredient)."""

    def __init__(self, weights: Path | None, imgsz: int = 512, conf: float = 0.25):
        self.model = None
        self.imgsz, self.conf = imgsz, conf
        if weights is not None and Path(weights).exists():
            from ultralytics import YOLO

            self.model = YOLO(str(weights))

    @property
    def available(self) -> bool:
        return self.model is not None

    def __call__(self, img_bgr: np.ndarray):
        """Returns (food_mask HxW bool, semantic HxW uint8 or None)."""
        if self.model is None:
            return np.ones(img_bgr.shape[:2], bool), None
        from pansense.seg.train_student import predict_semantic

        sem = predict_semantic(self.model, img_bgr, self.imgsz, self.conf)
        return sem > 0, sem


def default_student_weights(cfg: dict) -> Path | None:
    """Pick the student used as the food masker downstream.

    Downstream only needs 'food vs background', so prefer whichever student scored the higher
    food-vs-background IoU in results/student_comparison.json. Override with seg.masker in config.
    """
    forced = cfg.get("seg", {}).get("masker")
    order = ["pseudo2", "pseudo", "gt"]
    if forced in ("pseudo", "pseudo2", "gt"):
        order = [forced]
    else:
        comp = cfg["results_dir"] / "student_comparison.json"
        if comp.exists():
            import json

            c = json.loads(comp.read_text(encoding="utf-8"))
            scores = {k: c[k]["fg_iou"] for k in ("pseudo2", "pseudo", "gt") if k in c}
            order = sorted(scores, key=scores.get, reverse=True) + [k for k in order if k not in scores]
    for labels in order:
        w = cfg["runs_dir"] / "seg" / f"student_{labels}" / "weights" / "best.pt"
        if w.exists():
            return w
    return None


def mask_to_grid(mask: np.ndarray, g: int) -> np.ndarray:
    """Center-crop a full-res bool mask and pool it to the g x g patch grid (fraction per cell)."""
    h, w = mask.shape
    y0, x0, s = center_crop_box(h, w)
    crop = mask[y0:y0 + s, x0:x0 + s].astype(np.float32)
    return cv2.resize(crop, (g, g), interpolation=cv2.INTER_AREA)

"""Pure mask utilities (no torch): semantic mask <-> YOLO polygons, IoU metrics."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# FoodSeg103 category names. Index 0 is background; 1..103 are food classes.
FOODSEG103_CLASSES = [
    "background", "candy", "egg tart", "french fries", "chocolate", "biscuit", "popcorn",
    "pudding", "ice cream", "cheese butter", "cake", "wine", "milkshake", "coffee", "juice",
    "milk", "tea", "almond", "red beans", "cashew", "dried cranberries", "soy", "walnut",
    "peanut", "egg", "apple", "date", "apricot", "avocado", "banana", "strawberry", "cherry",
    "blueberry", "raspberry", "mango", "olives", "peach", "lemon", "pear", "fig", "pineapple",
    "grape", "kiwi", "melon", "orange", "watermelon", "steak", "pork", "chicken duck",
    "sausage", "fried meat", "lamb", "sauce", "crab", "fish", "shellfish", "shrimp", "soup",
    "bread", "corn", "hamburg", "pizza", "hanamaki baozi", "wonton dumplings", "pasta",
    "noodles", "rice", "pie", "tofu", "eggplant", "potato", "garlic", "cauliflower", "tomato",
    "kelp", "seaweed", "spring onion", "rape", "ginger", "okra", "lettuce", "pumpkin",
    "cucumber", "white radish", "carrot", "asparagus", "bamboo shoots", "broccoli",
    "celery stick", "cilantro mint", "snow peas", "cabbage", "bean sprouts", "onion", "pepper",
    "green beans", "French beans", "king oyster mushroom", "shiitake", "enoki mushroom",
    "oyster mushroom", "white button mushroom", "salad", "other ingredients",
]
assert len(FOODSEG103_CLASSES) == 104, len(FOODSEG103_CLASSES)

# Prompt-friendly names for the open-vocabulary detector (it has no idea what "rape" or
# "hamburg" mean in this dataset).
PROMPT_NAMES = {
    "rape": "bok choy", "hamburg": "hamburger", "chicken duck": "chicken",
    "hanamaki baozi": "steamed bun", "cheese butter": "cheese", "cilantro mint": "herbs",
    "other ingredients": "food", "fried meat": "fried meat", "soy": "soybeans",
}


def prompt_name(cls_name: str) -> str:
    return PROMPT_NAMES.get(cls_name, cls_name)


def semantic_to_yolo_lines(mask: np.ndarray, min_area: int = 64, eps_frac: float = 0.002) -> list[str]:
    """Convert a semantic mask (H,W) with 0=background, k>0=class k into YOLO-seg label lines.

    Each connected component becomes one instance polygon. YOLO class id = k - 1.
    """
    h, w = mask.shape[:2]
    lines: list[str] = []
    for k in np.unique(mask):
        if k == 0:
            continue
        binary = (mask == k).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < min_area:
                continue
            eps = eps_frac * cv2.arcLength(c, True)
            c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
            if len(c) < 3:
                continue
            coords = []
            for x, y in c:
                coords += [f"{x / w:.5f}", f"{y / h:.5f}"]
            lines.append(f"{int(k) - 1} " + " ".join(coords))
    return lines


def yolo_lines_to_semantic(lines: list[str], h: int, w: int) -> np.ndarray:
    """Rasterise YOLO-seg lines back to a semantic mask (used in tests and sanity checks)."""
    mask = np.zeros((h, w), np.uint8)
    polys = []
    for line in lines:
        parts = line.split()
        k = int(parts[0]) + 1
        pts = (np.array(parts[1:], np.float32).reshape(-1, 2) * np.array([w, h], np.float32)).astype(np.float32)
        polys.append((cv2.contourArea(pts), k, pts.round().astype(np.int32)))
    for _, k, pts in sorted(polys, key=lambda t: -t[0]):  # big first, small on top
        cv2.fillPoly(mask, [pts], int(k))
    return mask


def confusion(pred: np.ndarray, gt: np.ndarray, n_classes: int) -> np.ndarray:
    idx = gt.astype(np.int64) * n_classes + pred.astype(np.int64)
    return np.bincount(idx.ravel(), minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def iou_from_confusion(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    present = cm.sum(1) > 0
    fg = present.copy()
    fg[0] = False
    return {
        "mIoU_fg": float(np.nanmean(iou[fg])) if fg.any() else float("nan"),
        "mIoU_all": float(np.nanmean(iou[present])) if present.any() else float("nan"),
        "pixel_acc": float(tp.sum() / max(cm.sum(), 1)),
        "fg_iou": _binary_fg_iou(cm),
        "per_class_iou": {int(i): float(v) for i, v in enumerate(iou) if present[i]},
    }


def _binary_fg_iou(cm: np.ndarray) -> float:
    """IoU of 'any food' vs background, i.e. ignoring which food it is."""
    bg_bg = cm[0, 0]
    total = cm.sum()
    fg_fg = total - cm[0, :].sum() - cm[:, 0].sum() + bg_bg
    fp = cm[0, 1:].sum()
    fn = cm[1:, 0].sum()
    return float(fg_fg / max(fg_fg + fp + fn, 1))


def write_yolo_dataset_yaml(root: Path, names: list[str], out: Path) -> None:
    lines = [f"path: {root.as_posix()}", "train: images/train", "val: images/val", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

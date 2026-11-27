"""Score teacher pseudo-masks against FoodSeg103 ground truth.

Usage:  python -m pansense.seg.eval_teacher [--split val]
Writes results/teacher_quality.json (or teacher_quality_v2.json with --version v2)
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from pansense.common import load_config, save_json
from pansense.seg.masks import FOODSEG103_CLASSES, confusion, iou_from_confusion


def evaluate_dirs(pred_dir, gt_dir, n_classes=len(FOODSEG103_CLASSES)):
    cm = np.zeros((n_classes, n_classes), np.int64)
    n = 0
    for p in sorted(pred_dir.glob("*.png")):
        g = gt_dir / p.name
        if not g.exists():
            continue
        pred = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(g), cv2.IMREAD_GRAYSCALE)
        cm += confusion(pred, gt, n_classes)
        n += 1
    res = iou_from_confusion(cm)
    res["images"] = n
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = cfg["data_dir"] / "foodseg"
    sub = "pseudo_masks_v2" if args.version == "v2" else "pseudo_masks"
    res = evaluate_dirs(root / sub / args.split, root / "masks" / args.split)
    per = res.pop("per_class_iou")
    named = {FOODSEG103_CLASSES[k]: v for k, v in per.items() if k > 0}
    ranked = sorted(named.items(), key=lambda kv: kv[1])
    res["best_classes"] = dict(ranked[-8:][::-1])
    res["worst_classes"] = dict(ranked[:8])
    res["per_class_iou"] = named
    save_json(res, cfg["results_dir"] / f"teacher_quality{'_v2' if args.version == 'v2' else ''}.json")
    print(f"Teacher {args.version} vs GT on {res['images']} {args.split} images: "
          f"mIoU(food classes)={res['mIoU_fg']:.3f}  food-vs-bg IoU={res['fg_iou']:.3f}  "
          f"pixel acc={res['pixel_acc']:.3f}")


if __name__ == "__main__":
    main()

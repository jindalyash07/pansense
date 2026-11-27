"""Train the real-time student segmenter (YOLO-seg) on GT labels and on teacher pseudo-labels.

Both students see the same training images and are scored on the same ground-truth val set,
so the gap between them is the cost of replacing human masks with foundation-model masks.

Usage:
  python -m pansense.seg.train_student --labels gt
  python -m pansense.seg.train_student --labels pseudo
  python -m pansense.seg.train_student --labels pseudo2   # after teacher --refine
  python -m pansense.seg.train_student --compare        # writes results/student_comparison.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from pansense.common import get_device, load_config, load_json, save_json, seed_everything
from pansense.seg.masks import FOODSEG103_CLASSES, confusion, iou_from_confusion


def _yolo(weights: str):
    from ultralytics import YOLO

    try:
        return YOLO(weights)
    except Exception:  # older ultralytics without yolo11
        print(f"Could not load {weights}; falling back to yolov8n-seg.pt")
        return YOLO("yolov8n-seg.pt")


def train(cfg: dict, labels: str) -> Path:
    from pansense.seg.prepare_foodseg import build_yolo_dataset

    root = cfg["data_dir"] / "foodseg"
    s = cfg["seg"]["student"]
    if labels in ("pseudo", "pseudo2"):
        sub = "pseudo_masks_v2" if labels == "pseudo2" else "pseudo_masks"
        pseudo = root / sub / "train"
        if not any(pseudo.glob("*.png")):
            cmd = "teacher --refine" if labels == "pseudo2" else "teacher"
            raise SystemExit(f"No pseudo-masks in {pseudo}. Run: python -m pansense.seg.{cmd}")
        yolo_dir = root / f"yolo_{labels}"
        build_yolo_dataset(root, yolo_dir, pseudo, cfg["seg"]["min_component_px"])
    else:
        yolo_dir = root / "yolo_gt"
        if not (yolo_dir / "data.yaml").exists():
            build_yolo_dataset(root, yolo_dir, root / "masks" / "train", cfg["seg"]["min_component_px"])

    model = _yolo(s["model"])
    device = get_device(cfg["device"])
    model.train(
        data=str(yolo_dir / "data.yaml"), imgsz=s["imgsz"], epochs=s["epochs"], batch=s["batch"],
        workers=s["workers"], patience=s["patience"], seed=cfg["seed"],
        device=0 if device == "cuda" else "cpu", project=str(cfg["runs_dir"] / "seg"),
        name=f"student_{labels}", exist_ok=True, amp=True, plots=True,
    )
    best = cfg["runs_dir"] / "seg" / f"student_{labels}" / "weights" / "best.pt"
    print(f"Best weights: {best}")
    return best


def predict_semantic(model, img_bgr: np.ndarray, imgsz: int, conf: float = 0.25) -> np.ndarray:
    """Run the YOLO-seg student and paint its instances into a FoodSeg-style semantic mask."""
    h, w = img_bgr.shape[:2]
    sem = np.zeros((h, w), np.uint8)
    r = model.predict(img_bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
    if r.masks is None:
        return sem
    cls = r.boxes.cls.cpu().numpy().astype(int)
    polys = r.masks.xy
    items = []
    for k, poly in zip(cls, polys):
        if len(poly) < 3:
            continue
        pts = np.asarray(poly).round().astype(np.int32)
        items.append((cv2.contourArea(pts), k + 1, pts))
    for _, k, pts in sorted(items, key=lambda t: -t[0]):
        cv2.fillPoly(sem, [pts], int(k))
    return sem


def evaluate_student(cfg: dict, weights: Path) -> dict:
    from ultralytics import YOLO

    root = cfg["data_dir"] / "foodseg"
    s = cfg["seg"]["student"]
    model = YOLO(str(weights))
    metrics = model.val(data=str(root / "yolo_gt" / "data.yaml"), imgsz=s["imgsz"],
                        batch=s["batch"], verbose=False, plots=False)
    out = {
        "mask_mAP50": float(metrics.seg.map50),
        "mask_mAP50_95": float(metrics.seg.map),
        "box_mAP50": float(metrics.box.map50),
    }
    n = len(FOODSEG103_CLASSES)
    cm = np.zeros((n, n), np.int64)
    for p in tqdm(sorted((root / "images" / "val").glob("*.jpg")), desc=f"semantic eval {weights.parent.parent.name}"):
        gt = cv2.imread(str(root / "masks" / "val" / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE)
        pred = predict_semantic(model, cv2.imread(str(p)), s["imgsz"])
        cm += confusion(pred, gt, n)
    sem = iou_from_confusion(cm)
    out.update({k: sem[k] for k in ("mIoU_fg", "fg_iou", "pixel_acc")})
    return out


def compare(cfg: dict) -> None:
    res = {}
    for labels in ("gt", "pseudo", "pseudo2"):
        w = cfg["runs_dir"] / "seg" / f"student_{labels}" / "weights" / "best.pt"
        if w.exists():
            res[labels] = evaluate_student(cfg, w)
    tq = cfg["results_dir"] / "teacher_quality.json"
    if tq.exists():
        t = load_json(tq)
        res["teacher_on_train"] = {k: t[k] for k in ("mIoU_fg", "fg_iou", "pixel_acc")}
    tq2 = cfg["results_dir"] / "teacher_quality_v2.json"
    if tq2.exists():
        t = load_json(tq2)
        res["teacher_v2_on_train"] = {k: t[k] for k in ("mIoU_fg", "fg_iou", "pixel_acc")}
    for lab, key in (("pseudo", "pseudo_vs_gt_retained"), ("pseudo2", "pseudo2_vs_gt_retained")):
        if "gt" in res and lab in res:
            res[key] = {k: res[lab][k] / res["gt"][k] if res["gt"][k] else None
                        for k in ("mask_mAP50", "mIoU_fg", "fg_iou")}
    save_json(res, cfg["results_dir"] / "student_comparison.json")
    for k, v in res.items():
        print(k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--labels", choices=["gt", "pseudo", "pseudo2"], default="pseudo")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    if args.compare:
        compare(cfg)
    else:
        train(cfg, args.labels)


if __name__ == "__main__":
    main()

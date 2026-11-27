"""Foundation-model teacher: image tags -> boxes (Grounding DINO) -> masks (SAM).

For every training image we only know *which* ingredients are present (image-level tags,
cheap to collect). The teacher turns those tags into pixel masks. We then:
  1. score the pseudo-masks against FoodSeg103 ground truth  (pansense.seg.eval_teacher)
  2. train a small real-time student on them                (pansense.seg.train_student)

Usage:  python -m pansense.seg.teacher [--split train] [--limit N]
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm

from pansense.common import get_device, load_config, load_json, save_json
from pansense.seg.masks import FOODSEG103_CLASSES, prompt_name


class Teacher:
    def __init__(self, cfg: dict, device: str):
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                                  SamModel, SamProcessor)

        t = cfg["seg"]["teacher"]
        self.cfg = t
        self.device = device
        self.det_proc = AutoProcessor.from_pretrained(t["detector"])
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(t["detector"]).to(device).eval()
        self.sam_proc = SamProcessor.from_pretrained(t["segmenter"])
        self.sam = SamModel.from_pretrained(t["segmenter"]).to(device).eval()

    @torch.no_grad()
    def _ground(self, image_rgb: np.ndarray, names: list[str], box_thr: float):
        """Grounding DINO on a text prompt. Returns (labels, scores, boxes) sorted by score."""
        text = ". ".join(names) + "."
        inputs = self.det_proc(images=image_rgb, text=text, return_tensors="pt").to(self.device)
        outputs = self.det(**inputs)
        h, w = image_rgb.shape[:2]
        kw = dict(target_sizes=[(h, w)], text_threshold=self.cfg["text_threshold"])
        try:  # transformers >= 4.50 renamed box_threshold -> threshold
            res = self.det_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=box_thr, **kw)[0]
        except TypeError:
            res = self.det_proc.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=box_thr, **kw)[0]
        labels = res.get("text_labels", res.get("labels"))
        order = torch.argsort(res["scores"], descending=True).tolist()
        return ([str(labels[i]) for i in order], [float(res["scores"][i]) for i in order],
                [res["boxes"][i].tolist() for i in order])

    def detect(self, image_rgb: np.ndarray, class_ids: list[int], box_thr: float | None = None):
        """Return list of (class_id, score, [x0,y0,x1,y1])."""
        names = [prompt_name(FOODSEG103_CLASSES[k]) for k in class_ids]
        labels, scores, boxes = self._ground(image_rgb, names, box_thr or self.cfg["box_threshold"])
        dets, per_class = [], {}
        for lab, sc, bx in zip(labels, scores, boxes):
            k = _match_label(lab, names, class_ids)
            if k is None or per_class.get(k, 0) >= self.cfg["max_boxes_per_class"]:
                continue
            per_class[k] = per_class.get(k, 0) + 1
            dets.append((k, sc, bx))
        return dets

    @torch.no_grad()
    def sam_masks(self, image_rgb: np.ndarray, boxes: list) -> np.ndarray:
        """SAM masks for a list of boxes -> (n, H, W) bool."""
        inputs = self.sam_proc(image_rgb, input_boxes=[boxes], return_tensors="pt").to(self.device)
        out = self.sam(**inputs, multimask_output=False)
        return self.sam_proc.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
        )[0][:, 0].numpy()

    def segment(self, image_rgb: np.ndarray, dets) -> np.ndarray:
        """Paint SAM masks for each detection into one semantic mask (small objects on top)."""
        h, w = image_rgb.shape[:2]
        sem = np.zeros((h, w), np.uint8)
        if not dets:
            return sem
        masks = self.sam_masks(image_rgb, [d[2] for d in dets])
        for (k, _, _), m in sorted(zip(dets, masks), key=lambda t: -t[1].sum()):
            sem[m] = k
        return sem

    def __call__(self, image_rgb, class_ids):
        dets = self.detect(image_rgb, class_ids)
        return self.segment(image_rgb, dets), dets

    def refine(self, image_rgb: np.ndarray, class_ids: list[int], sem_v1: np.ndarray):
        """v2: recover what the first pass missed, without overwriting anything it labelled.

        1. Each tag absent from the v1 mask is searched for ALONE at a lower box threshold
           (single-phrase prompts ground much better than long multi-phrase ones).
        2. A generic "food" prompt finds remaining food regions. Those pixels are labelled only
           when exactly one tag is still unaccounted for (otherwise the class is ambiguous).
        Returns (sem_v2, stats).
        """
        r = self.cfg.get("refine", {})
        sem = sem_v1.copy()
        missing = [k for k in class_ids if not (sem == k).any()]
        stats = {"missing_before": len(missing), "recovered": 0, "food_fill_px": 0}
        new = []
        for k in missing:
            d = self.detect(image_rgb, [k], box_thr=r.get("missing_box_threshold", 0.20))
            new += d[: r.get("max_boxes_missing", 2)]
        food_boxes = []
        if r.get("food_fill", True):
            _, sc, bx = self._ground(image_rgb, ["food"], r.get("food_box_threshold", 0.25))
            food_boxes = bx[: r.get("max_food_boxes", 4)]
        boxes = [d[2] for d in new] + food_boxes
        if not boxes:
            return sem, stats
        masks = np.asarray(self.sam_masks(image_rgb, boxes), dtype=bool)
        bg = sem == 0
        for (k, _, _), m in sorted(zip(new, masks[: len(new)]), key=lambda t: -t[1].sum()):
            sem[m & bg] = k  # only fill background; never overwrite v1 labels
        still = [k for k in missing if not (sem == k).any()]
        stats["recovered"] = len(missing) - len(still)
        if food_boxes and len(still) == 1:
            food = masks[len(new):].any(0) & (sem == 0)
            sem[food] = still[0]
            stats["food_fill_px"] = int(food.sum())
            stats["recovered"] += int(food.any())
        return sem, stats


def _match_label(label: str, names: list[str], class_ids: list[int]):
    label = label.strip().lower()
    if not label:
        return None
    for n, k in zip(names, class_ids):  # exact
        if label == n.lower():
            return k
    for n, k in zip(names, class_ids):  # grounding dino may merge/split tokens
        if n.lower() in label or label in n.lower():
            return k
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--refine", action="store_true",
                    help="v2: start from pseudo_masks (v1) and recover missed ingredients -> pseudo_masks_v2")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg["device"])
    root = cfg["data_dir"] / "foodseg"
    tags = load_json(root / "tags.json")[args.split]
    v1_dir = root / "pseudo_masks" / args.split
    out_dir = root / ("pseudo_masks_v2" if args.refine else "pseudo_masks") / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher = Teacher(cfg, device)
    names = sorted(tags)[: args.limit] if args.limit else sorted(tags)
    t0, n_boxes, skipped = time.time(), 0, 0
    agg = {"missing_before": 0, "recovered": 0, "food_fill_px": 0, "images_touched": 0}
    for name in tqdm(names, desc=f"teacher{' v2' if args.refine else ''} {args.split}"):
        dst = out_dir / f"{name}.png"
        if dst.exists():
            skipped += 1
            continue
        img = cv2.imread(str(root / "images" / args.split / f"{name}.jpg"))[..., ::-1].copy()
        if args.refine:
            v1 = cv2.imread(str(v1_dir / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            if v1 is None:
                raise SystemExit(f"Missing v1 mask for {name}. Run the teacher without --refine first.")
            sem, st = teacher.refine(img, tags[name], v1) if tags[name] else (v1, {})
            for k in ("missing_before", "recovered", "food_fill_px"):
                agg[k] += st.get(k, 0)
            agg["images_touched"] += int(st.get("recovered", 0) > 0)
        else:
            sem, dets = teacher(img, tags[name]) if tags[name] else (np.zeros(img.shape[:2], np.uint8), [])
            n_boxes += len(dets)
        cv2.imwrite(str(dst), sem)
    dt = time.time() - t0
    labelled = len(names) - skipped
    info = {"split": args.split, "images": len(names), "labelled_now": labelled,
            "sec_per_image": dt / max(labelled, 1), "device": device}
    info.update(agg if args.refine else {"boxes": n_boxes})
    save_json(info, cfg["results_dir"] / f"teacher{'_v2' if args.refine else ''}_run_{args.split}.json")
    print(f"Pseudo-masks in {out_dir} ({dt / max(labelled, 1):.2f}s/img)")
    if args.refine:
        print(f"  tags missing after v1: {agg['missing_before']}, recovered: {agg['recovered']} "
              f"on {agg['images_touched']} images (only counts images processed in this run)")


if __name__ == "__main__":
    main()

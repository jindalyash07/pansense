"""Download FoodSeg103 from the Hugging Face hub and write a fixed train/val subset to disk.

Output (under data/foodseg):
  images/{train,val}/<id>.jpg      RGB images
  masks/{train,val}/<id>.png       semantic masks (0 = background, 1..103 = food)
  tags.json                        {split: {id: [class ids on image]}}  (image-level tags)
  yolo_gt/                         YOLO-seg dataset built from the ground-truth masks

Usage:  python -m pansense.seg.prepare_foodseg
"""
from __future__ import annotations

import argparse
import shutil

import cv2
import numpy as np
from tqdm import tqdm

from pansense.common import load_config, save_json, seed_everything
from pansense.seg.masks import FOODSEG103_CLASSES, semantic_to_yolo_lines, write_yolo_dataset_yaml


def main(cfg_path=None):
    cfg = load_config(cfg_path)
    seed_everything(cfg["seed"])
    from datasets import load_dataset

    scfg = cfg["seg"]
    out = cfg["data_dir"] / "foodseg"
    tags = {}
    plan = {"train": ("train", scfg["train_subset"]), "val": ("validation", scfg["val_subset"])}
    for split, (hf_split, n) in plan.items():
        ds = load_dataset(scfg["hf_dataset"], split=hf_split)
        rng = np.random.default_rng(cfg["seed"])
        idx = sorted(rng.choice(len(ds), size=min(n, len(ds)), replace=False).tolist())
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "masks" / split).mkdir(parents=True, exist_ok=True)
        tags[split] = {}
        for i in tqdm(idx, desc=f"FoodSeg103 {split}"):
            row = ds[int(i)]
            img = np.array(row["image"].convert("RGB"))
            mask = np.array(row["label"])
            if mask.ndim == 3:
                mask = mask[..., 0]
            mask = mask.astype(np.uint8)
            scale = 1024 / max(img.shape[:2])  # some images are >5k px; cap for speed and disk
            if scale < 1:
                size = (round(img.shape[1] * scale), round(img.shape[0] * scale))
                img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            name = f"{split}_{i:05d}"
            cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img[..., ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / "masks" / split / f"{name}.png"), mask)
            present = [int(k) for k in np.unique(mask) if 0 < k < len(FOODSEG103_CLASSES)]
            tags[split][name] = present
    save_json(tags, out / "tags.json")
    build_yolo_dataset(out, out / "yolo_gt", train_mask_dir=out / "masks" / "train",
                       min_area=scfg["min_component_px"])
    print(f"Done. {len(tags['train'])} train / {len(tags['val'])} val images in {out}")


def build_yolo_dataset(foodseg_dir, yolo_dir, train_mask_dir, min_area=64):
    """Build a YOLO-seg dataset. Train labels come from `train_mask_dir` (GT or pseudo);
    val labels ALWAYS come from ground truth so both students are scored the same way."""
    yolo_dir.mkdir(parents=True, exist_ok=True)
    for split, mask_dir in (("train", train_mask_dir), ("val", foodseg_dir / "masks" / "val")):
        img_out = yolo_dir / "images" / split
        lbl_out = yolo_dir / "labels" / split
        if img_out.exists():
            shutil.rmtree(img_out)
        if lbl_out.exists():
            shutil.rmtree(lbl_out)
        img_out.mkdir(parents=True)
        lbl_out.mkdir(parents=True)
        n = 0
        for img_path in sorted((foodseg_dir / "images" / split).glob("*.jpg")):
            m_path = mask_dir / f"{img_path.stem}.png"
            if not m_path.exists():
                continue
            mask = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
            lines = semantic_to_yolo_lines(mask, min_area=min_area)
            shutil.copy2(img_path, img_out / img_path.name)
            (lbl_out / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            n += 1
        print(f"  {yolo_dir.name}/{split}: {n} images")
    write_yolo_dataset_yaml(yolo_dir, FOODSEG103_CLASSES[1:], yolo_dir / "data.yaml")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    main(ap.parse_args().config)

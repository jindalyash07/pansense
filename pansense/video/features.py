"""Sample frames from videos, mask the food with the student, embed with frozen DINOv2.

Two modes:

* default (curated): for each kept video, only the curated [start_s, end_s] span is embedded,
  written to data/features/<video_id>.npz with t measured from start_s.

* --full (recommended): every kept video is embedded END TO END, once, for one or more
  backbones in the same pass (the food mask is computed once and shared). Written to
  data/features_full/<backbone>/<video_id>.npz with absolute t. Curation then becomes a free
  slice at load time (pansense.video.progress.load_videos), so editing start_s/end_s in the
  manifest never requires re-running the GPU.

Each .npz holds:
  t         (N,)      seconds (absolute in --full mode)
  cls       (N, D)    DINOv2 CLS token
  mean      (N, D)    mean of all patch tokens
  food      (N, D)    mean of patch tokens over food pixels (falls back to `mean`)
  coverage  (N,)      fraction of the frame the student labels as food
  dish      str

Usage:
  python -m pansense.video.features
  python -m pansense.video.features --full --backbones facebook/dinov2-small,facebook/dinov2-base
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from pansense.backbone import DinoBackbone, FoodMasker, default_student_weights, mask_to_grid, preprocess
from pansense.common import get_device, load_config
from pansense.video.collect import read_manifest


def backbone_tag(name: str) -> str:
    return name.rstrip("/").split("/")[-1]


def full_features_dir(cfg: dict, backbone: str | None = None) -> Path:
    return cfg["data_dir"] / "features_full" / backbone_tag(backbone or cfg["features"]["backbone"])


def iter_frames(path, fps: float, start_s: float, end_s: float | None):
    """Seek-based sampler for a short span (used by the demo and the curated mode)."""
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    end_s = min(end_s, n / native) if end_s else n / native
    t = start_s
    while t < end_s:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break
        yield t - start_s, frame
        t += 1.0 / fps
    cap.release()


def iter_frames_sequential(path, fps: float):
    """Decode the whole video once, front to back, keeping ~fps frames per second.
    Much faster than seeking for long videos. Yields (absolute_t, frame)."""
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = native / fps
    nxt, i = 0.0, 0
    while True:
        if i + 1e-6 >= nxt:
            ok, frame = cap.read()
            if not ok:
                break
            yield i / native, frame
            nxt += step
        elif not cap.grab():
            break
        i += 1
    cap.release()


def pooled(patches: torch.Tensor, grid_w: np.ndarray, min_w: float = 1.0):
    """patches (g,g,D) tensor, grid_w (g,g) weights -> mean and food-weighted mean (D,)."""
    mean = patches.mean(dim=(0, 1))
    w = torch.from_numpy(grid_w).to(patches)
    if float(w.sum()) < min_w:
        return mean, mean
    food = (patches * w[..., None]).sum(dim=(0, 1)) / w.sum()
    return mean, food


def _kept_rows(cfg):
    rows = [r for r in read_manifest(cfg["data_dir"] / "videos" / "manifest.csv")
            if str(r.get("keep", "1")).strip() not in ("0", "", "false")]
    if not rows:
        raise SystemExit("No kept videos. Run pansense.video.collect and review the manifest.")
    return rows


class Embedder:
    """One DINOv2 backbone plus accumulators for a single video."""

    def __init__(self, name: str, device: str, img_size: int):
        self.name, self.device = name, device
        self.model = DinoBackbone(name).to(device).eval()
        if device == "cuda":
            self.model = self.model.half()
        self.dtype = next(self.model.parameters()).dtype
        self.g = img_size // self.model.patch
        self.reset()

    def reset(self):
        self.cls, self.mean, self.food = [], [], []

    @torch.no_grad()
    def add(self, xs: list[np.ndarray], masks_full: list[np.ndarray]):
        x = torch.from_numpy(np.stack(xs)).to(self.device, self.dtype)
        cls, patches = self.model(x)
        for j in range(x.shape[0]):
            m, f = pooled(patches[j].float(), mask_to_grid(masks_full[j], self.g))
            self.mean.append(m.cpu().numpy())
            self.food.append(f.cpu().numpy())
        self.cls.append(cls.float().cpu().numpy())

    def save(self, dst: Path, ts, covs, dish):
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dst, t=np.array(ts, np.float32), cls=np.concatenate(self.cls).astype(np.float32),
            mean=np.stack(self.mean).astype(np.float32), food=np.stack(self.food).astype(np.float32),
            coverage=np.array(covs, np.float32), dish=dish)


@torch.no_grad()
def run_full(cfg, backbones: list[str], batch: int):
    device = get_device(cfg["device"])
    vcfg, fcfg = cfg["video"], cfg["features"]
    rows = _kept_rows(cfg)
    weights = default_student_weights(cfg)
    masker = FoodMasker(weights, cfg["seg"]["student"]["imgsz"])
    print(f"Food masking: {'student ' + str(weights) if masker.available else 'OFF (no student weights)'}")
    embedders = [Embedder(b, device, fcfg["img_size"]) for b in backbones]
    print("Backbones: " + ", ".join(backbones))
    for r in tqdm(rows, desc="videos (full)"):
        dsts = [full_features_dir(cfg, e.name) / f"{r['video_id']}.npz" for e in embedders]
        todo = [(e, d) for e, d in zip(embedders, dsts) if not d.exists()]
        if not todo:
            continue
        path = cfg["data_dir"] / r["path"]
        if not path.exists():
            print(f"  missing file for {r['video_id']}, skipping")
            continue
        for e, _ in todo:
            e.reset()
        ts, covs, xs, ms = [], [], [], []

        def flush():
            for e, _ in todo:
                e.add(xs, ms)
            xs.clear()
            ms.clear()

        for t, frame in iter_frames_sequential(path, vcfg["fps"]):
            if frame.shape[0] > 480:  # same working resolution as the demo
                frame = cv2.resize(frame, (int(frame.shape[1] * 480 / frame.shape[0]), 480))
            mask, _ = masker(frame)
            ts.append(t)
            covs.append(float(mask.mean()))
            xs.append(preprocess(frame, fcfg["img_size"]))
            ms.append(mask)
            if len(xs) == batch:
                flush()
        if xs:
            flush()
        if len(ts) < 10:
            print(f"  skip {r['video_id']}: only {len(ts)} frames")
            continue
        for e, d in todo:
            e.save(d, ts, covs, r["dish"])
    for b in backbones:
        print(f"Features in {full_features_dir(cfg, b)}")


@torch.no_grad()
def run_curated(cfg, batch: int):
    device = get_device(cfg["device"])
    vcfg, fcfg = cfg["video"], cfg["features"]
    rows = _kept_rows(cfg)
    weights = default_student_weights(cfg)
    masker = FoodMasker(weights, cfg["seg"]["student"]["imgsz"])
    print(f"Food masking: {'student ' + str(weights) if masker.available else 'OFF (no student weights)'}")
    emb = Embedder(fcfg["backbone"], device, fcfg["img_size"])
    out_dir = cfg["data_dir"] / "features"
    for r in tqdm(rows, desc="videos"):
        dst = out_dir / f"{r['video_id']}.npz"
        if dst.exists():
            continue
        start = float(r.get("start_s") or 0)
        end = float(r["end_s"]) if str(r.get("end_s", "")).strip() else None
        emb.reset()
        ts, covs, xs, ms = [], [], [], []
        for t, frame in iter_frames(cfg["data_dir"] / r["path"], vcfg["fps"], start, end):
            mask, _ = masker(frame)
            ts.append(t)
            covs.append(float(mask.mean()))
            xs.append(preprocess(frame, fcfg["img_size"]))
            ms.append(mask)
            if len(xs) == batch:
                emb.add(xs, ms); xs.clear(); ms.clear()
        if xs:
            emb.add(xs, ms)
        if len(ts) < 10:
            print(f"  skip {r['video_id']}: only {len(ts)} frames")
            continue
        emb.save(dst, ts, covs, r["dish"])
    print(f"Features in {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--full", action="store_true", help="embed whole videos once; curation slices later")
    ap.add_argument("--backbones", default=None,
                    help="comma-separated HF names for --full (default: features.backbone from config)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.full:
        names = [b.strip() for b in (args.backbones or cfg["features"]["backbone"]).split(",") if b.strip()]
        run_full(cfg, names, args.batch)
    else:
        run_curated(cfg, args.batch)


if __name__ == "__main__":
    main()

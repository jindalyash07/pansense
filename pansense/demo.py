"""Run the full pipeline on a cooking video and write an annotated demo video.

Per sampled frame: student segmenter -> ingredient masks; DINOv2 + probe -> doneness heatmap;
temporal head -> progress; policy -> action. Everything is drawn on the frame.

Usage:
  python -m pansense.demo --video path/to/clip.mp4 [--start 5 --end 300] [--out results/demo.mp4]
  python -m pansense.demo --video-id <id from manifest>
"""
from __future__ import annotations

import argparse
from collections import deque

import cv2
import numpy as np
import torch

from pansense.backbone import (DinoBackbone, FoodMasker, center_crop_box, default_student_weights,
                               mask_to_grid, preprocess)
from pansense.common import get_device, load_config
from pansense.policy import CookingPolicy
from pansense.seg.masks import FOODSEG103_CLASSES
from pansense.video.collect import read_manifest
from pansense.video.features import iter_frames, pooled

ACTION_COLORS = {"WAIT": (180, 180, 180), "STIR": (0, 200, 255), "CHECK HEAT": (0, 120, 255),
                 "STOP HEAT / PLATE": (60, 60, 255)}
PANEL_W = 340


def palette(n=104, seed=7):
    rng = np.random.default_rng(seed)
    p = rng.integers(40, 255, (n, 3)).astype(np.uint8)
    p[0] = 0
    return p


def draw_frame(frame, sem, patch_map, food_grid, dec, t, show_heat=True, class_names=False):
    h, w = frame.shape[:2]
    vis = frame.copy()
    if sem is not None:
        # Downstream only uses food vs background, so draw that as an outline. FoodSeg103 ingredient
        # names come from plated-dish photos and don't transfer to food mid-cook (--class-names shows them).
        m = (sem > 0).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (80, 255, 80), 2, cv2.LINE_AA)
        if class_names:
            for k in np.unique(sem):
                ys, xs = np.nonzero(sem == k)
                if k == 0 or len(xs) < 0.01 * h * w:
                    continue
                cv2.putText(vis, FOODSEG103_CLASSES[k], (int(xs.mean()), int(ys.mean())),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if show_heat and patch_map is not None:
        y0, x0, s = center_crop_box(h, w)
        heat = cv2.resize(patch_map.astype(np.float32), (s, s), interpolation=cv2.INTER_CUBIC)
        wmask = cv2.resize(food_grid.astype(np.float32), (s, s), interpolation=cv2.INTER_LINEAR)
        hm = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        roi = vis[y0:y0 + s, x0:x0 + s].astype(np.float32)
        a = (0.45 * np.clip(wmask, 0, 1))[..., None]
        vis[y0:y0 + s, x0:x0 + s] = (roi * (1 - a) + hm * a).astype(np.uint8)

    panel = np.full((h, PANEL_W, 3), 24, np.uint8)
    y = 36

    def txt(s, scale=0.6, color=(235, 235, 235), dy=30, thick=1):
        nonlocal y
        cv2.putText(panel, s, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        y += dy

    txt("PanSense", 0.8, (255, 255, 255), 40, 2)
    txt(f"t = {t:6.1f} s")
    txt(f"state: {dec.state}")
    # progress bar
    cv2.rectangle(panel, (16, y - 14), (PANEL_W - 16, y + 6), (70, 70, 70), -1)
    cv2.rectangle(panel, (16, y - 14), (16 + int((PANEL_W - 32) * dec.progress), y + 6), (80, 200, 120), -1)
    y += 30
    txt(f"progress  {dec.progress:.2f}")
    rate = "--" if np.isnan(dec.rate_per_min) else f"{dec.rate_per_min:.3f}/min"
    txt(f"rate      {rate}")
    txt(f"uneven    {dec.unevenness:.2f}")
    y += 10
    color = ACTION_COLORS.get(dec.action, (120, 255, 120))
    txt("ACTION", 0.55, (160, 160, 160), 30)
    txt(dec.action, 0.75, color, 32, 2)
    txt(dec.reason, 0.45, (190, 190, 190), 24)
    return np.hstack([vis, panel])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--video-id", default=None)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--fps", type=float, default=None, help="decision rate; defaults to config video.fps")
    ap.add_argument("--out", default=None)
    ap.add_argument("--use-final-model", action="store_true",
                    help="with --video-id: use the model trained on ALL clips (by default the demo clip is held out)")
    ap.add_argument("--class-names", action="store_true", help="draw FoodSeg103 ingredient names")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg["device"])

    if args.video_id:
        row = next(r for r in read_manifest(cfg["data_dir"] / "videos" / "manifest.csv")
                   if r["video_id"] == args.video_id)
        path = cfg["data_dir"] / row["path"]
        start = float(row.get("start_s") or 0)
        end = float(row["end_s"]) if str(row.get("end_s", "")).strip() else None
    else:
        path, start, end = args.video, args.start, args.end
    fps = args.fps or cfg["video"]["fps"]
    out = args.out or str(cfg["results_dir"] / f"demo_{(args.video_id or 'clip')}.mp4")

    backbone = DinoBackbone(cfg["features"]["backbone"]).to(device).eval()
    g = cfg["features"]["img_size"] // backbone.patch
    import joblib

    from pansense.video.progress import BASE_FRAMES, change_features

    pdir = cfg["runs_dir"] / "progress"
    if args.video_id and not args.use_final_model:
        # Honest demo: refit the (fast) heads on every clip except this one, so the video shows
        # the model on footage it has never seen. Takes a few seconds.
        from pansense.video.progress import FusionModel, LinearProbe, load_videos

        others = [v for v in load_videos(cfg) if v["id"] != args.video_id]
        D = others[0]["food"].shape[1]
        hp = LinearProbe().fit(np.concatenate([v["food_chg"][:, :D] for v in others]),
                               np.concatenate([v["y"] for v in others]))
        hw, hb = hp.w.astype(np.float32), float(hp.b)
        fusion = FusionModel(seed=cfg["seed"]).fit(others)
        print(f"Demo clip held out: heads refit on the other {len(others)} clips.")
    else:
        hz = np.load(pdir / "linear_change.npz")
        hw, hb = hz["w"], float(hz["b"])
        fusion = joblib.load(pdir / "fusion.joblib")
    w_probe, b_probe = torch.from_numpy(hw).to(device), hb
    base_buf: list[np.ndarray] = []
    base = None
    min_cov = cfg["video"]["min_food_coverage"]
    masker = FoodMasker(default_student_weights(cfg), cfg["seg"]["student"]["imgsz"])
    policy = CookingPolicy(cfg["policy"], cfg["progress"]["states"], cfg["progress"]["state_edges"])

    writer = None
    log = []
    for t, frame in iter_frames(path, fps, start, end):
        if frame.shape[0] != 480:
            frame = cv2.resize(frame, (int(frame.shape[1] * 480 / frame.shape[0]), 480))
        food_mask, sem = masker(frame)
        grid = mask_to_grid(food_mask, g)
        x = torch.from_numpy(preprocess(frame, cfg["features"]["img_size"]))[None].to(device)
        _, patches = backbone(x)
        patches = patches[0].float()
        _, food_feat = pooled(patches, grid)
        food_np = food_feat.cpu().numpy()
        if base is None:
            # reference "raw food" appearance = first frames where enough food is visible
            if food_mask.mean() >= min_cov:
                base_buf.append(food_np)
            if len(base_buf) >= BASE_FRAMES:
                base = np.mean(base_buf, 0)
        if base is None:
            patch_map, p_raw = None, 0.0
        else:
            bt = torch.from_numpy(base).to(patches)
            patch_map = ((patches - bt) @ w_probe + b_probe).clamp(0, 1).cpu().numpy()
            p_raw = float(fusion.predict_raw(change_features(food_np, base), t)[0])
        dec = policy.step(t, p_raw, patch_map, grid)
        log.append({"t": t, "p_raw": p_raw, **{k: v for k, v in dec.__dict__.items()}})
        vis = draw_frame(frame, sem, patch_map, grid, dec, t, class_names=args.class_names)
        if writer is None:
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), max(fps * 4, 4),
                                     (vis.shape[1], vis.shape[0]))
        writer.write(vis)
    if writer is None:
        raise SystemExit(f"No frames read from {path}")
    writer.release()
    import json

    with open(out.rsplit(".", 1)[0] + "_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1, default=float)
    actions = [d["action"] for d in log if d["action"] != "WAIT"]
    print(f"Wrote {out} ({len(log)} frames). Non-WAIT actions: {actions[:20]}")


if __name__ == "__main__":
    main()

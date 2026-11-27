# PanSense

**Seeing what's in the pan, how done it is, and what to do next — from a single overhead camera.**

PanSense is a perception-to-action pipeline for a cooking robot, built only from public data:

```
 frame ─► [Student YOLO-seg] ─► ingredient masks ──────────┐
   │                                                         ▼
   └──► [DINOv2-S, frozen] ─► patch tokens ─► food-pooled ─► change since food went in ─┐
                                  │                                          clock ──► [Fusion GBM] ─► progress
                                  └─► [linear probe per patch] ─► doneness heatmap ──────────────────┤
                                                                                       ▼
                                                    [Decision layer] ─► WAIT / STIR / ADD / CHECK HEAT / STOP
```

![PanSense demo on a held-out stir-fry clip](docs/demo.gif)

*Held-out stir-fry clip: the progress models were refit on the other 88 clips first. Green outlines are the
segmenter's food mask, the colour overlay is the per-patch doneness map, and the panel shows progress and the
action with its reason. Public videos aren't a fixed robot camera: here the segmenter also outlines the
ingredient bowls beside the pan.*

## What's in it

**Stage 1 — Ingredient segmentation, distilled from foundation models.**
For each FoodSeg103 training image we keep only its *image-level tags* (which ingredients are present).
Grounding DINO turns the tags into boxes and SAM turns the boxes into masks. We then
(a) score these pseudo-masks against the human masks and (b) train a 2.9M-parameter YOLO-seg student on
them, next to an identical student trained on the human masks. The gap between the two students is
the measured cost of replacing pixel annotation with foundation models.

Results on 2,000 training images: the teacher reaches 0.70 food-vs-background IoU. A **v2 pass** re-searches each
tag the first pass missed on its own, at a lower threshold, and fills leftover food when exactly one tag is
unaccounted for. That lifts the teacher to 0.75 and the student's food-vs-background IoU from 67% to 72% of the
human-mask student, at a small cost in ingredient naming (mIoU 0.146 → 0.130), because some fills pick the wrong
ingredient. Downstream only needs *where* the food is, so the masker used later is whichever student scores
highest on food-vs-background, which is the human-mask student.

**Stage 2 — Self-supervised doneness from video.**
89 curated public cooking clips across 7 dishes (onions, fried egg, scrambled eggs, pancakes,
stir-fry, mushrooms, potatoes; about two hours of footage), trimmed to
"food enters pan → done". The label is free: progress = normalised time. Frozen DINOv2 features are
pooled over the food pixels found by the Stage 1 student.

What I learned building it:
* **Raw features mostly encode *which video* it is** (camera, pan, lighting), not doneness: a linear
  probe on them barely beats a constant guess and fails on unseen dishes.
* **Representing each frame as *change since the food went in*** (feature minus the first frames, plus
  cosine distance) fixes most of that: unseen-dish rank correlation 0.27 → 0.91,
  better on 88 of 89 videos. It is causal, since the
  robot has seen the first frames.
* **A plain timer is the honest baseline**, and it is strong, because the label *is* time. Vision earns
  its place when cooking speed changes (heat, quantity, pan), so the evaluation includes a
  **speed test** that re-times held-out clips 0.5×–2×.
* The model the robot uses is a **fusion** of change features (PCA-32) and the clock, gradient-boosted
  and trained on speed-augmented clips so it learns when the clock is misleading. Progress is made
  monotone (cooking doesn't undo itself). On unseen dishes it beats the timer at every tested speed,
  0.5×–2× (better on 58–77 of 89 videos per speed, bootstrap P > 0.99), including normal speed
  (error 0.207 → 0.166). On the earlier 30-clip set the normal-speed gap was not significant; tripling
  the data resolved it.
* **A bigger backbone doesn't help.** DINOv2-base (86M) vs small (22M), same pipeline: base is marginally
  better on unseen videos of known dishes (MAE 0.150 vs 0.153) but worse on unseen dishes (0.172 vs 0.166),
  at roughly twice the latency. The robot keeps DINOv2-small.
* Every number carries a **95% bootstrap interval over videos**, and key claims are **paired tests**
  on the same held-out videos, so small gaps aren't over-read.
* A linear probe on (patch − reference) gives a **doneness heatmap** whose food-weighted mean equals the
  frame-level probe exactly (tested). Uneven heatmaps drive STIR. A GRU temporal head is kept as an
  ablation; it overfit on the first 30-clip set and was dropped.

Evaluated on unseen videos and **unseen dishes** (leave-one-dish-out), against constant and timer
baselines and CLS / all-patch / food-patch / change-feature ablations.

**Stage 3 — Decisions and deployment.**
An explainable policy (STOP > recipe ADD cues > STIR on uneven doneness > CHECK HEAT when progress
stalls > WAIT) with EMA smoothing and cooldowns. Every model is exported to ONNX (plus a dynamic INT8
DINOv2 for CPU-only hardware) and benchmarked: PyTorch fp32/fp16, ONNX Runtime CPU/CUDA, INT8 drift.
`pansense.demo` renders a video with the food outline, doneness heatmap, progress and the action
with its reason. By default the demo clip is **held out**: the heads are refit on the other clips first,
so the video shows the model on footage it has never seen. STIR fires only when unevenness clearly
exceeds that camera's own running noise floor, since the patch map always has some spread.

Results: see [RESULTS.md](RESULTS.md) (generated from `results/*.json`).

## Setup (Windows, NVIDIA GPU)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -m pytest -q          # 13 fast tests, no downloads
```

## Run

```powershell
.\scripts\run_all.ps1
```

or step by step:

| Step | Command | Notes |
|---|---|---|
| FoodSeg103 subset | `python -m pansense.seg.prepare_foodseg` | 2000 train / 600 val by default |
| Teacher pseudo-masks | `python -m pansense.seg.teacher` | resumable; `--limit 200` for a quick look |
| Teacher quality | `python -m pansense.seg.eval_teacher` | vs human masks |
| Students | `python -m pansense.seg.train_student --labels pseudo` then `--labels gt`, then `--compare` | |
| Videos | `python -m pansense.video.collect` | then curate `data/videos/manifest.csv` |
| Features | `python -m pansense.video.features` | uses the Stage 1 student for food masks |
| Progress models | `python -m pansense.video.progress` | both protocols + final models |
| Export + latency | `python -m pansense.export` | |
| Report | `python -m pansense.report` | writes RESULTS.md |
| Demo | `python -m pansense.demo --video-id <id>` | or `--video clip.mp4` |

All settings live in `configs/default.yaml`. On a 4 GB GPU keep `seg.student.batch` at 8 (drop to 4 on OOM).

## Limitations (honest ones)

* Normalised time is a proxy for doneness, and the speed test simulates speed changes by re-timing clips
  rather than filming real ones. A few videos (burnt-egg time-lapses, pancake flips) stretch the proxy.
* Public videos are not a fixed robot camera: angles, cuts and lighting vary. A fixed pan camera,
  as on a cooking robot, should be an easier domain.
* FoodSeg103 images are plated dishes, not food mid-cook in a pan; the student transfers imperfectly.
* The policy thresholds are hand-set; with robot logs they should be fit to real outcomes.

## Layout

```
pansense/
  seg/          prepare_foodseg, teacher, eval_teacher, train_student, masks
  video/        collect, features, progress
  backbone.py   DINOv2 wrapper + student food masker
  policy.py     decision layer
  export.py     ONNX export + latency benchmark
  demo.py       annotated demo video
  report.py     RESULTS.md
configs/default.yaml
tests/
```

## Data and credits

* [FoodSeg103](https://xiongweiwu.github.io/foodseg103.html) (Wu et al., 2021), via the Hugging Face mirror
  `EduardoPacheco/FoodSeg103`. Cite the original paper if you use it.
* Cooking clips are public YouTube videos used only to compute features for research; they are **not**
  redistributed here. `data/videos/manifest.csv` lists each video ID with the curated start and end times,
  so the dataset can be rebuilt with `python -m pansense.video.collect` followed by the curation.
* Models: DINOv2 (Meta), Grounding DINO (IDEA Research), SAM (Meta), YOLO11 (Ultralytics).


"""Fast tests that need no downloads or GPU: python -m pytest -q"""
import numpy as np
import pytest

from pansense.policy import CookingPolicy
from pansense.seg.masks import (FOODSEG103_CLASSES, confusion, iou_from_confusion,
                                semantic_to_yolo_lines, yolo_lines_to_semantic)
from pansense.video.progress import LinearProbe, done_time, score, windows

CFG = {
    "seed": 0,
    "progress": {"state_edges": [0.33, 0.8], "temporal_window": 4, "epochs": 3, "lr": 1e-3, "rank_weight": 0.5},
    "policy": {"ema_alpha": 0.5, "done_threshold": 0.85, "stir_unevenness": 0.18, "stir_cooldown_s": 20,
               "stall_window_s": 45, "stall_min_gain": 0.03, "stall_cooldown_s": 30, "stall_warmup_s": 60,
               "recipe": [{"at": 0.45, "action": "ADD salt"}]},
}


def test_class_list():
    assert len(FOODSEG103_CLASSES) == 104 and FOODSEG103_CLASSES[0] == "background"


def test_mask_polygon_roundtrip():
    m = np.zeros((120, 160), np.uint8)
    m[10:60, 10:70] = 24          # egg
    m[70:110, 90:150] = 74        # tomato
    m[30:40, 30:40] = 94          # onion on top of egg (hole-free overlap)
    lines = semantic_to_yolo_lines(m, min_area=20)
    assert {int(l.split()[0]) for l in lines} == {23, 73, 93}
    back = yolo_lines_to_semantic(lines, 120, 160)
    res = iou_from_confusion(confusion(back, m, 104))
    assert res["mIoU_fg"] > 0.9 and res["fg_iou"] > 0.95


def test_iou_perfect_and_disjoint():
    gt = np.zeros((10, 10), np.uint8); gt[:5] = 3
    assert iou_from_confusion(confusion(gt, gt, 104))["mIoU_fg"] == 1.0
    pred = np.zeros_like(gt); pred[5:] = 3
    assert iou_from_confusion(confusion(pred, gt, 104))["fg_iou"] == 0.0


def test_linear_probe_patch_consistency():
    """Mean of per-patch predictions == prediction on the mean-pooled feature (heatmap is faithful)."""
    rng = np.random.default_rng(0)
    d = 16
    w_true = rng.normal(size=d)
    X = rng.normal(size=(500, d)); y = np.clip(X @ w_true * 0.05 + 0.5, 0, 1)
    probe = LinearProbe().fit(X, y)
    patches = rng.normal(size=(8, 8, d)) * 0.1
    per_patch = patches @ probe.w + probe.b
    pooled = patches.mean((0, 1)) @ probe.w + probe.b
    assert abs(per_patch.mean() - pooled) < 1e-9
    assert np.abs(probe.predict(X) - y).mean() < 0.05


def test_windows_causal():
    f = np.arange(6, dtype=np.float32)[:, None]
    w = windows(f, 3)
    assert w.shape == (6, 3, 1)
    assert w[0, :, 0].tolist() == [0, 0, 0] and w[4, :, 0].tolist() == [2, 3, 4]


def _fake_videos(n=6, frames=40, d=12, seed=0):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=d)
    vids = []
    for i in range(n):
        y = np.linspace(0, 1, frames).astype(np.float32)
        feats = (y[:, None] * direction + rng.normal(scale=0.3, size=(frames, d))).astype(np.float32)
        vids.append({"id": f"v{i}", "dish": "a" if i % 2 else "b", "t": np.arange(frames, dtype=np.float32) * 2,
                     "y": y, "cls": feats, "mean": feats, "food": feats,
                     "food_chg": feats - feats[:3].mean(0)})
    return vids


def test_score_and_done_time():
    vids = _fake_videos(2)
    perfect = score(vids, [v["y"] for v in vids], CFG)
    assert perfect["MAE"] == 0 and perfect["state_acc"] == 1.0 and perfect["spearman"] > 0.99
    t = np.arange(10.0); p = np.linspace(0, 1, 10)
    assert 7 <= done_time(t, p, 0.85, alpha=1.0) <= 8


def test_protocol_runs_and_learns():
    pytest.importorskip("torch")
    from pansense.video.progress import run_protocol

    vids = _fake_videos(6)
    idx = np.arange(6)
    splits = [(idx[idx % 3 != k], idx[idx % 3 == k]) for k in range(3)]
    agg, curves, recs = run_protocol(vids, splits, CFG, "cpu", use_temporal=True)
    assert agg["linear_food"]["MAE"] < agg["baseline_const"]["MAE"]
    assert agg["linear_food"]["spearman"] > 0.8
    assert "temporal_food" in agg and len(curves) == 6


def test_policy_sequence():
    pol = CookingPolicy(CFG["policy"])
    flat = np.full((4, 4), 0.3)
    acts = []
    for i, p in enumerate(np.linspace(0, 1, 21)):
        acts.append(pol.step(i * 10.0, float(p), flat, np.ones((4, 4))).action)
    assert acts[0] == "WAIT"
    assert "ADD salt" in acts and acts.count("ADD salt") == 1
    assert acts[-1] == "STOP HEAT / PLATE"
    assert acts.index("ADD salt") < acts.index("STOP HEAT / PLATE")


def test_policy_stir_relative_and_cooldown():
    pol = CookingPolicy(CFG["policy"])
    w = np.ones((4, 4))
    noisy = np.full((4, 4), 0.3); noisy[::2, ::2] = 0.7   # this camera's normal noise (std ~0.17)
    uneven = np.zeros((4, 4)); uneven[:, :2] = 0.6        # half the pan much further along (std 0.3)
    early = [pol.step(float(i), 0.2, noisy, w).action for i in range(12)]
    assert "STIR" not in early                            # noise floor alone never triggers
    a1 = pol.step(12.0, 0.2, uneven, w).action
    a2 = pol.step(17.0, 0.2, uneven, w).action
    a3 = pol.step(45.0, 0.2, uneven, w).action
    assert (a1, a2, a3) == ("STIR", "WAIT", "STIR")


def test_policy_stall():
    pol = CookingPolicy({**CFG["policy"], "recipe": []})
    acts = [pol.step(t, 0.2, None, None).action for t in range(0, 120, 5)]
    assert "CHECK HEAT" not in acts[:12]                 # nothing before warm-up (60 s)
    assert acts[12] == "CHECK HEAT" and acts.count("CHECK HEAT") == 2   # t=60 and t=90 (30 s cooldown)


def test_change_features_and_monotone():
    from pansense.video.progress import change_features, smooth_monotone

    f = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    c = change_features(f, f[0])
    assert c.shape == (3, 3) and np.allclose(c[0], 0) and c[2, -1] == pytest.approx(1.0)
    s = smooth_monotone(np.array([0.1, 0.5, 0.2, 0.9]), alpha=1.0)
    assert s.tolist() == [0.1, 0.5, 0.5, 0.9]


def test_fusion_beats_timer_when_speed_changes():
    from pansense.video.progress import FusionModel, timer_predict

    vids = _fake_videos(8, frames=40)
    rng = np.random.default_rng(1)
    for v in vids:  # each clip cooks at its own speed: same appearance path, different duration
        v["t"] = v["t"] * rng.uniform(0.5, 2.0)
        v["food_chg"] = v["food"] - v["food"][:3].mean(0)
    tr, te = vids[:6], vids[6:]
    m = FusionModel(n_pca=4, seed=0).fit(tr)
    T = np.mean([v["t"][-1] for v in tr])
    fus = np.mean([np.abs(m.predict_video(v, 2.0) - v["y"]).mean() for v in te])
    tim = np.mean([np.abs(timer_predict(v, T, 2.0) - v["y"]).mean() for v in te])
    assert fus < tim


def test_policy_progress_never_decreases():
    pol = CookingPolicy(CFG["policy"])
    ps = [pol.step(float(i), p).progress for i, p in enumerate([0.2, 0.6, 0.1, 0.1, 0.7])]
    assert all(b >= a for a, b in zip(ps, ps[1:]))


EGG, TOMATO, ONION = (FOODSEG103_CLASSES.index(n) for n in ("egg", "tomato", "onion"))


def _fake_teacher(ground_results, masks):
    """Teacher with the foundation models replaced by fixed outputs."""
    pytest.importorskip("torch")
    from pansense.seg.teacher import Teacher

    t = Teacher.__new__(Teacher)
    t.cfg = {"box_threshold": 0.3, "text_threshold": 0.25, "max_boxes_per_class": 4, "refine": {}}
    calls = iter(ground_results)
    t._ground = lambda img, names, thr: next(calls)
    t.sam_masks = lambda img, boxes: masks[: len(boxes)]
    return t


def test_teacher_refine_recovers_missing_tag_without_overwriting():
    v1 = np.zeros((10, 10), np.uint8); v1[:5] = EGG               # egg found by v1, tomato missed
    tomato = np.zeros((10, 10), bool); tomato[3:8, 3:8] = True   # overlaps the egg rows 3-4
    t = _fake_teacher([(["tomato"], [0.22], [[3, 3, 8, 8]]),     # per-tag pass finds tomato
                       ([], [], [])], [tomato])                    # generic food pass finds nothing
    sem, st = t.refine(np.zeros((10, 10, 3), np.uint8), [EGG, TOMATO], v1)
    assert st["missing_before"] == 1 and st["recovered"] == 1
    assert (sem[:5] == EGG).all()                                  # v1 labels untouched
    assert (sem[5:8, 3:8] == TOMATO).all()                            # tomato filled into background only


def test_teacher_food_fill_only_when_unambiguous():
    v1 = np.zeros((10, 10), np.uint8); v1[:3] = EGG
    food = np.zeros((10, 10), bool); food[6:9] = True
    one_missing = _fake_teacher([([], [], []), (["food"], [0.5], [[0, 6, 10, 9]])], [food])
    sem, st = one_missing.refine(np.zeros((10, 10, 3), np.uint8), [EGG, TOMATO], v1)
    assert (sem[6:9] == TOMATO).all() and st["food_fill_px"] == 30
    two_missing = _fake_teacher([([], [], []), ([], [], []), (["food"], [0.5], [[0, 6, 10, 9]])], [food])
    sem2, st2 = two_missing.refine(np.zeros((10, 10, 3), np.uint8), [EGG, TOMATO, ONION], v1)
    assert (sem2[6:9] == 0).all() and st2["food_fill_px"] == 0     # ambiguous: leave as background

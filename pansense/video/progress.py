"""Self-supervised cooking-progress models on frozen DINOv2 features.

Label: within a curated clip (food in pan -> done), progress = normalised time in [0, 1].
No manual annotation. Two models:
  * linear probe (ridge) on food-pooled patch features. Because it is linear and the pooled
    feature is the mean of patch tokens, applying the same probe to each patch gives a spatial
    doneness map whose food-weighted average equals the frame prediction (used for STIR cues).
  * causal temporal head (GRU over the last K frames) trained with MSE + pairwise ordering loss.
  * fusion (the model the robot uses): "change since the food went in" features + the clock,
    gradient-boosted, trained on clips re-timed to 0.5x-2x speed so it learns when the clock
    is misleading (different heat, quantity, pan). Output is made monotone (cooking does not undo).

Baselines: constant 0.5, and a timer (elapsed / average training clip length) - the honest
competitor, since the label itself is normalised time.

Protocols: grouped K-fold over videos (seen dishes, unseen videos), leave-one-dish-out, and a
speed test that re-times held-out clips to 0.5x..2x.

Usage:  python -m pansense.video.progress
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from pansense.common import get_device, load_config, save_json, seed_everything

FEATURE_KEYS = ("cls", "mean", "food")
SPEEDS = (0.5, 0.75, 1.0, 1.5, 2.0)
BASE_FRAMES = 3  # frames averaged as the "raw food" reference


def change_features(feats: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Appearance change since the food went in: (f - base) and cosine distance to base.
    Causal: base comes only from the first frames, which the robot has already seen."""
    f = np.atleast_2d(feats)
    nf = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
    nb = base / max(np.linalg.norm(base), 1e-6)
    return np.concatenate([f - base, 1 - nf @ nb[:, None]], axis=1)


def smooth_monotone(p: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """Causal EMA followed by a running max."""
    s = np.empty_like(p, dtype=np.float64)
    c = float(p[0])
    for i, x in enumerate(p):
        c = float(x) if i == 0 else alpha * float(x) + (1 - alpha) * c
        s[i] = c
    return np.maximum.accumulate(s)


# ---------------------------------------------------------------- data
def _make_video(vid, dish, t, z, keep_mask):
    t = t[keep_mask]
    y = (t - t.min()) / max(t.max() - t.min(), 1e-6)
    v = {"id": vid, "dish": dish, "t": t - t.min(), "y": y.astype(np.float32),
         **{k: z[k][keep_mask] for k in FEATURE_KEYS}}
    v["food_chg"] = change_features(v["food"], v["food"][:BASE_FRAMES].mean(0))
    return v


def load_videos(cfg) -> list[dict]:
    """Load curated clips. Prefers whole-video features (data/features_full/<backbone>/, from
    `features --full`) and slices each to its manifest [start_s, end_s]; falls back to the
    pre-sliced data/features/."""
    from pansense.video.collect import read_manifest
    from pansense.video.features import full_features_dir

    min_cov = cfg["video"]["min_food_coverage"]
    vids = []
    full = full_features_dir(cfg)
    if full.exists() and any(full.glob("*.npz")):
        rows = [r for r in read_manifest(cfg["data_dir"] / "videos" / "manifest.csv")
                if str(r.get("keep", "1")).strip() not in ("0", "", "false")]
        for r in rows:
            p = full / f"{r['video_id']}.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=False)
            start = float(r.get("start_s") or 0)
            end = float(r["end_s"]) if str(r.get("end_s", "")).strip() else np.inf
            span = (z["t"] >= start) & (z["t"] <= end)
            keep = span & (z["coverage"] >= min_cov)
            if keep.sum() < 10:
                continue
            vids.append(_make_video(r["video_id"], r["dish"], z["t"].astype(np.float32), z, keep))
        cfg.setdefault("_feature_source", str(full))
        return vids
    for p in sorted((cfg["data_dir"] / "features").glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        keep = z["coverage"] >= min_cov
        if keep.sum() < 10:
            continue
        vids.append(_make_video(p.stem, str(z["dish"]), z["t"], z, keep))
    cfg.setdefault("_feature_source", str(cfg["data_dir"] / "features"))
    return vids


def stack(vids, key):
    X = np.concatenate([v[key] for v in vids])
    y = np.concatenate([v["y"] for v in vids])
    return X, y


# ---------------------------------------------------------------- metrics
def state_of(p, edges):
    return np.digitize(p, edges)


def done_time(t, p, thr, alpha=0.3):
    """First time the EMA-smoothed progress crosses thr (what the robot would act on)."""
    s = 0.0
    for i, (ti, pi) in enumerate(zip(t, p)):
        s = pi if i == 0 else alpha * pi + (1 - alpha) * s
        if s >= thr:
            return float(ti)
    return float(t[-1])


METRICS = ("MAE", "spearman", "state_acc", "done_err_s")
N_BOOT = 2000


def per_video(v, p, cfg) -> dict:
    edges = cfg["progress"]["state_edges"]
    thr = cfg["policy"]["done_threshold"]
    true_t = float(v["t"][np.argmax(v["y"] >= thr)])
    return {"id": v["id"], "MAE": float(np.abs(p - v["y"]).mean()),
            "spearman": float(spearmanr(p, v["y"]).correlation) if len(p) > 2 and np.std(p) > 1e-9 else 0.0,
            "state_acc": float((state_of(p, edges) == state_of(v["y"], edges)).mean()),
            "done_err_s": abs(done_time(v["t"], p, thr, cfg["policy"]["ema_alpha"]) - true_t)}


def summarize(recs: list[dict], ci: bool = False, seed: int = 0) -> dict:
    """Mean over videos (median for done-time error). With ci=True, adds 95% intervals from a
    bootstrap over videos - the unit that actually varies (camera, pan, cook)."""
    arr = {m: np.array([r[m] for r in recs], float) for m in METRICS}
    stat = {m: (np.median if m == "done_err_s" else np.mean) for m in METRICS}
    out = {m: float(stat[m](arr[m])) for m in METRICS}
    out["done_time_err_s_median"] = out["done_err_s"]
    out["videos"] = len(recs)
    if ci and len(recs) > 2:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(recs), (N_BOOT, len(recs)))
        for m in METRICS:
            boots = stat[m](arr[m][idx], axis=1)
            out[f"{m}_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def paired(recs_a: list[dict], recs_b: list[dict], metric: str = "MAE", seed: int = 0) -> dict:
    """Is A better than B on the same videos? Bootstrap the mean per-video difference (A - B)."""
    a = np.array([r[metric] for r in recs_a]); b = np.array([r[metric] for r in recs_b])
    assert [r["id"] for r in recs_a] == [r["id"] for r in recs_b], "paired records must align"
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), (N_BOOT, len(d)))
    boots = d[idx].mean(1)
    lower_better = metric in ("MAE", "done_err_s")
    return {"metric": metric, "mean_diff": float(d.mean()),
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_A_better": float(((boots < 0) if lower_better else (boots > 0)).mean()),
            "videos_A_better": int(((d < 0) if lower_better else (d > 0)).sum()), "videos": len(d)}


def score(vids, preds, cfg) -> dict:
    return summarize([per_video(v, p, cfg) for v, p in zip(vids, preds)])


# ---------------------------------------------------------------- linear probe
class LinearProbe:
    def fit(self, X, y):
        self.scaler = StandardScaler().fit(X)
        self.ridge = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(self.scaler.transform(X), y)
        # fold the scaler into one affine map: p = w . x + b
        self.w = self.ridge.coef_ / self.scaler.scale_
        self.b = float(self.ridge.intercept_ - (self.scaler.mean_ * self.w).sum())
        return self

    def predict(self, X):
        return np.clip(X @ self.w + self.b, 0, 1)


# ---------------------------------------------------------------- fusion (vision + clock)
class FusionModel:
    """PCA(change features) + elapsed/avg-duration -> gradient boosting, speed-augmented."""

    def __init__(self, n_pca: int = 32, seed: int = 42):
        self.n_pca, self.seed = n_pca, seed

    def _x(self, chg, t):
        return np.concatenate([self.pca.transform(np.atleast_2d(chg)), (np.atleast_1d(t) / self.T)[:, None]], 1)

    def fit(self, vids, key="food_chg"):
        from sklearn.decomposition import PCA
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.key = key
        self.T = float(np.mean([v["t"][-1] for v in vids]))
        Xall = np.concatenate([v[key] for v in vids])
        self.pca = PCA(min(self.n_pca, *Xall.shape), random_state=self.seed).fit(Xall)
        X = np.concatenate([self._x(v[key], v["t"] * s) for v in vids for s in SPEEDS])
        y = np.concatenate([v["y"] for v in vids for _ in SPEEDS])
        self.gbm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                 random_state=self.seed).fit(X, y)
        return self

    def predict_raw(self, chg, t):
        return np.clip(self.gbm.predict(self._x(chg, t)), 0, 1)

    def predict_video(self, v, speed=1.0):
        return smooth_monotone(self.predict_raw(v[self.key], v["t"] * speed))


def timer_predict(v, T, speed=1.0):
    return np.clip(v["t"] * speed / T, 0, 1)


# ---------------------------------------------------------------- temporal head
def _torch():
    import torch

    return torch


def build_temporal(dim: int, hidden: int = 128):
    torch = _torch()

    class TemporalHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Linear(dim, hidden), torch.nn.GELU())
            self.gru = torch.nn.GRU(hidden, hidden, batch_first=True)
            self.head = torch.nn.Linear(hidden, 1)

        def forward(self, x):  # x (B, K, D) -> progress at the last step (B,)
            h, _ = self.gru(self.proj(x))
            return torch.sigmoid(self.head(h[:, -1])).squeeze(-1)

    return TemporalHead()


def windows(feat: np.ndarray, k: int) -> np.ndarray:
    """Causal windows: window i ends at frame i (left-padded by repeating frame 0)."""
    pad = np.concatenate([np.repeat(feat[:1], k - 1, 0), feat])
    idx = np.arange(len(feat))[:, None] + np.arange(k)[None]
    return pad[idx]


def train_temporal(vids, key, cfg, device, epochs=None, verbose=False):
    torch = _torch()
    pc = cfg["progress"]
    k = pc["temporal_window"]
    Xw = [windows(v[key], k) for v in vids]
    Y = [v["y"] for v in vids]
    model = build_temporal(vids[0][key].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=pc["lr"], weight_decay=1e-2)
    epochs = epochs or pc["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    rng = np.random.default_rng(cfg["seed"])
    per_video = 32
    for ep in range(epochs):
        model.train()
        tot = 0.0
        # each step: 8 random videos x 32 windows; enough steps to see every frame ~once per epoch
        steps = max(1, sum(len(y) for y in Y) // (8 * per_video))
        for _ in range(steps):
            xs, ys, gid = [], [], []
            for j, vi in enumerate(rng.choice(len(vids), size=min(8, len(vids)), replace=False)):
                sel = rng.choice(len(Y[vi]), size=min(per_video, len(Y[vi])), replace=False)
                xs.append(Xw[vi][sel]); ys.append(Y[vi][sel]); gid.append(np.full(len(sel), j))
            x = torch.from_numpy(np.concatenate(xs)).float().to(device)
            y = torch.from_numpy(np.concatenate(ys)).float().to(device)
            g = torch.from_numpy(np.concatenate(gid)).to(device)
            p = model(x)
            mse = torch.nn.functional.mse_loss(p, y)
            same = g[:, None] == g[None, :]
            later = (y[:, None] - y[None, :]) > 0.05          # i is later than j by a margin
            pairs = same & later
            rank = torch.relu(0.02 - (p[:, None] - p[None, :]))[pairs].mean() if pairs.any() else p.sum() * 0
            loss = mse + pc["rank_weight"] * rank
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach())
        sched.step()
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"    epoch {ep:3d} loss {tot:.4f}")
    return model


def predict_temporal(model, vids, key, cfg, device):
    torch = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for v in vids:
            x = torch.from_numpy(windows(v[key], cfg["progress"]["temporal_window"])).float().to(device)
            out.append(model(x).cpu().numpy())
    return out


# ---------------------------------------------------------------- protocols
def _recs(test_v, preds, cfg):
    return [per_video(v, p, cfg) for v, p in zip(test_v, preds)]


def run_protocol(vids, splits, cfg, device, use_temporal=True):
    """splits: list of (train_idx, test_idx). Returns (metrics per model with 95% CIs,
    held-out curves, per-video records per model)."""
    recs = defaultdict(list)
    curves = {}
    for tr, te in splits:
        train_v = [vids[i] for i in tr]
        test_v = [vids[i] for i in te]
        T = float(np.mean([v["t"][-1] for v in train_v]))
        recs["baseline_const"] += _recs(test_v, [np.full_like(v["y"], 0.5) for v in test_v], cfg)
        recs["baseline_timer"] += _recs(test_v, [timer_predict(v, T) for v in test_v], cfg)
        for key in FEATURE_KEYS:
            probe = LinearProbe().fit(*stack(train_v, key))
            recs[f"linear_{key}"] += _recs(test_v, [probe.predict(v[key]) for v in test_v], cfg)
        probe = LinearProbe().fit(*stack(train_v, "food_chg"))
        recs["linear_food_change"] += _recs(
            test_v, [smooth_monotone(probe.predict(v["food_chg"])) for v in test_v], cfg)
        if use_temporal:
            model = train_temporal(train_v, "food", cfg, device)
            recs["temporal_food"] += _recs(test_v, predict_temporal(model, test_v, "food", cfg, device), cfg)
        fusion = FusionModel(seed=cfg["seed"]).fit(train_v)
        preds = [fusion.predict_video(v) for v in test_v]
        recs["fusion_vision_clock"] += _recs(test_v, preds, cfg)
        for v, p in zip(test_v, preds):
            curves[v["id"]] = {"dish": v["dish"], "t": v["t"].tolist(), "y": v["y"].tolist(), "p": p.tolist(),
                               "timer": timer_predict(v, T).tolist()}
    agg = {name: summarize(r, ci=True, seed=cfg["seed"]) for name, r in recs.items()}
    return agg, curves, recs


PAIRS = (("fusion_vision_clock", "baseline_timer", "MAE"),
         ("fusion_vision_clock", "linear_food_change", "MAE"),
         ("linear_food_change", "linear_food", "MAE"),
         ("linear_food_change", "linear_food", "spearman"))


def compare_pairs(recs, seed=0) -> dict:
    return {f"{a} vs {b} ({m})": paired(recs[a], recs[b], m, seed) for a, b, m in PAIRS if a in recs and b in recs}


def speed_test(vids, splits, cfg) -> dict:
    """Re-time held-out clips (as if cooked faster/slower). Per speed: MAE with 95% CI per model,
    and a paired fusion-vs-timer comparison."""
    fitted = []
    for tr, te in splits:
        train_v = [vids[i] for i in tr]
        fitted.append(([vids[i] for i in te], float(np.mean([v["t"][-1] for v in train_v])),
                       LinearProbe().fit(*stack(train_v, "food_chg")), FusionModel(seed=cfg["seed"]).fit(train_v)))
    out = {name: {} for name in ("timer", "vision_only", "fusion_vision_clock")}
    out["fusion_vs_timer"] = {}
    for s in SPEEDS:
        errs = defaultdict(list)
        for test_v, T, probe, fusion in fitted:
            for v in test_v:
                errs["timer"].append({"id": v["id"], "MAE": float(np.abs(timer_predict(v, T, s) - v["y"]).mean())})
                errs["vision_only"].append({"id": v["id"], "MAE": float(np.abs(
                    smooth_monotone(probe.predict(v["food_chg"])) - v["y"]).mean())})
                errs["fusion_vision_clock"].append({"id": v["id"], "MAE": float(np.abs(
                    fusion.predict_video(v, s) - v["y"]).mean())})
        rng = np.random.default_rng(cfg["seed"])
        idx = rng.integers(0, len(errs["timer"]), (N_BOOT, len(errs["timer"])))
        for name, e in errs.items():
            a = np.array([r["MAE"] for r in e])
            boots = a[idx].mean(1)
            out[name][f"x{s}"] = {"MAE": float(a.mean()),
                                  "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        out["fusion_vs_timer"][f"x{s}"] = paired(errs["fusion_vision_clock"], errs["timer"], "MAE", cfg["seed"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-temporal", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    device = get_device(cfg["device"])
    vids = load_videos(cfg)
    dishes = sorted({v["dish"] for v in vids})
    print(f"{len(vids)} videos, {sum(len(v['y']) for v in vids)} frames, dishes: {dishes}")
    print(f"features: {cfg.get('_feature_source')}  ({cfg['features']['backbone']})")
    if len(vids) < 6:
        raise SystemExit("Need at least 6 usable videos.")
    groups = np.arange(len(vids))
    k = min(5, len(vids))
    seen = list(GroupKFold(k).split(groups, groups=groups))
    lodo = [(np.array([i for i, v in enumerate(vids) if v["dish"] != d]),
             np.array([i for i, v in enumerate(vids) if v["dish"] == d])) for d in dishes if len(dishes) > 1]

    results = {"n_videos": len(vids), "dishes": dishes}
    results["unseen_videos"], curves, recs = run_protocol(vids, seen, cfg, device, not args.no_temporal)
    results["paired_unseen_videos"] = compare_pairs(recs, cfg["seed"])
    if lodo:
        results["unseen_dish"], _, recs_d = run_protocol(vids, lodo, cfg, device, not args.no_temporal)
        results["paired_unseen_dish"] = compare_pairs(recs_d, cfg["seed"])
        vid_dish = {v["id"]: v["dish"] for v in vids}
        results["per_dish_unseen_dish"] = {
            d: {name: summarize([r for r in rs if vid_dish[r["id"]] == d])
                for name, rs in recs_d.items() if name in ("baseline_timer", "linear_food_change", "fusion_vision_clock")}
            for d in dishes}
        results["speed_test_unseen_dish"] = speed_test(vids, lodo, cfg)
    save_json(results, cfg["results_dir"] / "progress_eval.json")
    save_json(curves, cfg["results_dir"] / "progress_curves.json")

    # final models on all data
    out = cfg["runs_dir"] / "progress"
    out.mkdir(parents=True, exist_ok=True)
    probe = LinearProbe().fit(*stack(vids, "food"))
    np.savez(out / "linear_food.npz", w=probe.w.astype(np.float32), b=np.float32(probe.b))
    # Heatmap probe: linear on (f - base). Linear + mean-pooled features means the food-weighted
    # mean of the per-patch map equals the frame-level prediction exactly.
    D = vids[0]["food"].shape[1]
    hp = LinearProbe().fit(np.concatenate([v["food_chg"][:, :D] for v in vids]), np.concatenate([v["y"] for v in vids]))
    np.savez(out / "linear_change.npz", w=hp.w.astype(np.float32), b=np.float32(hp.b))
    import joblib

    # Import the class by its package path so the pickle records "pansense.video.progress.FusionModel",
    # not "__main__.FusionModel" (which other entry points such as export/demo cannot load).
    from pansense.video.progress import FusionModel as _Fusion

    joblib.dump(_Fusion(seed=cfg["seed"]).fit(vids), out / "fusion.joblib")
    if not args.no_temporal:
        torch = _torch()
        model = train_temporal(vids, "food", cfg, device, verbose=True)
        torch.save({"state_dict": model.state_dict(), "dim": vids[0]["food"].shape[1],
                    "window": cfg["progress"]["temporal_window"]}, out / "temporal_food.pt")
    for proto in ("unseen_videos", "unseen_dish"):
        if proto in results:
            print(f"\n{proto}  (mean over videos, [95% CI by video bootstrap]):")
            for name, m in results[proto].items():
                lo, hi = m.get("MAE_ci", [np.nan, np.nan])
                print(f"  {name:20s} MAE {m['MAE']:.3f} [{lo:.3f}-{hi:.3f}]  rho {m['spearman']:.3f}  "
                      f"state {m['state_acc']:.3f}  done-err {m['done_time_err_s_median']:.1f}s")
            for key, c in results.get(f"paired_{proto}", {}).items():
                print(f"    paired {key}: diff {c['mean_diff']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}]  "
                      f"A better on {c['videos_A_better']}/{c['videos']} videos  (bootstrap P={c['p_A_better']:.2f})")
    if "speed_test_unseen_dish" in results:
        st = results["speed_test_unseen_dish"]
        print("\nspeed test (unseen dish, MAE [95% CI]; clip re-timed as if cooked faster/slower):")
        for name in ("timer", "vision_only", "fusion_vision_clock"):
            print(f"  {name:20s} " + "  ".join(f"{k}: {v['MAE']:.3f} [{v['ci'][0]:.2f}-{v['ci'][1]:.2f}]"
                                              for k, v in st[name].items()))
        print("  fusion beats timer on: " + "  ".join(
            f"{k}: {c['videos_A_better']}/{c['videos']} videos (P={c['p_A_better']:.2f})"
            for k, c in st["fusion_vs_timer"].items()))

if __name__ == "__main__":
    main()

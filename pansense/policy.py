"""Decision layer: turns per-frame perception into cooking actions.

Inputs each step: time, raw progress from the temporal head, a patch-level progress map from
the linear probe, and the food mask on the patch grid. Outputs one action plus the signals
behind it, so every decision is explainable on the demo overlay.

Priority: STOP > ADD (recipe cue) > STIR (uneven browning) > CHECK HEAT (stalled) > WAIT
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Decision:
    action: str
    progress: float
    state: str
    unevenness: float
    rate_per_min: float
    reason: str


@dataclass
class CookingPolicy:
    cfg: dict
    states: list = field(default_factory=lambda: ["raw", "cooking", "done"])
    state_edges: list = field(default_factory=lambda: [0.33, 0.8])

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.p = None
        self.p_shown = 0.0
        self.hist: list[tuple[float, float]] = []
        self.last_stir = -1e9
        self.last_check = -1e9
        self.unev_hist: list[float] = []
        self.fired: set[int] = set()
        self.stopped = False

    @staticmethod
    def unevenness(patch_map: np.ndarray | None, food_w: np.ndarray | None) -> float:
        """Weighted std of patch-level progress over food cells (0 if unknown)."""
        if patch_map is None:
            return 0.0
        w = np.ones_like(patch_map) if food_w is None else food_w.astype(np.float64)
        if w.sum() < 4:  # too little food visible to judge
            return 0.0
        m = (patch_map * w).sum() / w.sum()
        return float(np.sqrt(((patch_map - m) ** 2 * w).sum() / w.sum()))

    def _rate(self, t: float, window_s: float = 30.0) -> float:
        pts = [(ti, pi) for ti, pi in self.hist if ti >= t - window_s]
        if len(pts) < 3 or pts[-1][0] - pts[0][0] < 5:
            return float("nan")
        ts, ps = np.array(pts).T
        slope = np.polyfit(ts, ps, 1)[0]
        return float(slope * 60.0)

    def step(self, t: float, p_raw: float, patch_map=None, food_w=None) -> Decision:
        c = self.cfg
        a = c["ema_alpha"]
        self.p = p_raw if self.p is None else a * p_raw + (1 - a) * self.p
        # cooking does not undo itself: never report less progress than already reported
        self.p_shown = max(getattr(self, "p_shown", 0.0), float(np.clip(self.p, 0, 1)))
        p = self.p_shown
        self.hist.append((t, p))
        state = self.states[int(np.digitize(p, self.state_edges))]
        unev = self.unevenness(patch_map, food_w)
        rate = self._rate(t)

        if self.stopped or p >= c["done_threshold"]:
            self.stopped = True
            return Decision("STOP HEAT / PLATE", p, state, unev, rate, f"progress {p:.2f} >= {c['done_threshold']}")
        for i, cue in enumerate(c.get("recipe", [])):
            if i not in self.fired and p >= cue["at"]:
                self.fired.add(i)
                return Decision(cue["action"], p, state, unev, rate, f"recipe cue at {cue['at']:.2f}")
        # STIR is relative to this camera's own noise floor: the patch map always has some spread,
        # so fire only when unevenness clearly exceeds its running median (and an absolute floor).
        if unev > 0:
            self.unev_hist.append(unev)
        ratio = c.get("stir_ratio", 1.4)
        warm = len(self.unev_hist) >= c.get("stir_warmup_frames", 10)
        thr = max(c["stir_unevenness"], ratio * float(np.median(self.unev_hist))) if warm else float("inf")
        if unev >= thr and t - self.last_stir >= c["stir_cooldown_s"]:
            self.last_stir = t
            return Decision("STIR", p, state, unev, rate, f"uneven doneness (std {unev:.2f} > {thr:.2f})")
        # Stalled = progress gained less than stall_min_gain over a whole stall_window_s (progress is
        # held flat between increases, so short plateaus are normal and must not trigger this).
        win = c.get("stall_window_s", 45)
        past = [pi for ti, pi in self.hist if ti <= t - win]
        if (t >= c["stall_warmup_s"] and past and p - past[-1] < c.get("stall_min_gain", 0.03)
                and t - self.last_check >= c.get("stall_cooldown_s", 30)):
            self.last_check = t
            return Decision("CHECK HEAT", p, state, unev, rate,
                            f"progress +{p - past[-1]:.2f} in last {win:.0f}s")
        return Decision("WAIT", p, state, unev, rate, "on track")

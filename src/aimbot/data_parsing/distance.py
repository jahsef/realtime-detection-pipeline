"""Target range from its box, per track: ridge regression on box shape + recent history.

A single box can't tell "far" from "partly hidden" or "turned", but a track can: over a
few hundred ms the same target shows its full size at some point. So each track keeps
its last WINDOW frames of angular size, and a ridge model (cubic polynomial features)
maps the current shape plus that history to the target's effective width in studs.
Range = effective width / angular width, smoothed per track in log space.

Angles go through the real pinhole camera from where the box sits, not size / (px per
radian): at the centre the true focal length is (W/2) / tan(hfov/2), and off-axis
boxes are stretched.

The weights (distance_ridge.json) are fit on simulated targets by
`python -m tests.support.drop_bench --export`; see tests/support/posesim.py for what the
simulation covers and what it guesses. Nothing in here knows about range directly: every
feature is scale-free, so the model learns body shape, not distances.
"""

import json
import math
from collections import OrderedDict
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).with_name("distance_ridge.json")
N_FEATURES = 7
POLY_DEGREE = 3


def poly_index(n_features=N_FEATURES, degree=POLY_DEGREE):
    """(terms, degree) feature indices for every monomial up to `degree`, with index
    n_features standing for the constant 1. Row 0 is the bias. Training and inference
    both expand through this, so the weight order always matches."""
    one = n_features
    rows = [(one,) * degree]
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(n_features), d):
            rows.append(combo + (one,) * (degree - d))
    return np.array(rows, dtype=np.intp)


def poly_expand(x, index):
    """x (N, F) -> (N, terms)."""
    z = np.concatenate([x, np.ones((len(x), 1))], 1)
    return np.prod(z[:, index], axis=2)


class _Track:
    __slots__ = ("law", "lah", "ratio", "n", "i", "log_d")

    def __init__(self, window):
        self.law = np.empty(window)
        self.lah = np.empty(window)
        self.ratio = np.empty(window)
        self.n = 0          # frames held, up to window
        self.i = 0          # next write slot
        self.log_d = None   # smoothed log range


class RidgeDistance:
    """Per-track range estimator. estimate() once per frame for the aimed-at track."""

    MAX_TRACKS = 64

    def __init__(self, screen_hw, hfov_rad, capture_hw, model_path=MODEL_PATH):
        m = json.loads(Path(model_path).read_text())
        self.mu = np.asarray(m["mu"], dtype=np.float64)
        self.sd = np.asarray(m["sd"], dtype=np.float64)
        self.w = np.asarray(m["w"], dtype=np.float64)
        self.window = int(m["window_frames"])
        self.alpha = float(m["ema_alpha"])
        self.index = poly_index()
        if self.w.shape != (len(self.index),) or self.mu.shape != (N_FEATURES,):
            raise ValueError(f"{model_path}: weights don't match {N_FEATURES} features, "
                             f"degree {POLY_DEGREE}")
        self.half_w = screen_hw[1] / 2
        self.tan_half_hfov = math.tan(hfov_rad / 2)
        # the capture window is centred on the screen, so its centre is the optical axis
        self.cx = capture_hw[1] / 2
        self.cy = capture_hw[0] / 2
        # the cubic as a dense (F+1)^3 tensor, so a frame costs two tiny matmuls instead
        # of expanding 120 monomials. The standardisation is folded in too: with
        # z = A @ [x, 1], the tensor over raw [x, 1] is W contracted with A on each axis.
        n = N_FEATURES + 1
        tensor = np.zeros((n, n, n))
        for weight, (i, j, k) in zip(self.w, self.index):
            tensor[i, j, k] += weight
        a = np.eye(n)
        a[:N_FEATURES, :N_FEATURES] /= self.sd[:, None]
        a[:N_FEATURES, N_FEATURES] = -self.mu / self.sd
        tensor = np.einsum("ijk,ia,jb,kc->abc", tensor, a, a, a)
        self._w2 = tensor.reshape(n * n, n)
        self._z = np.ones(n)
        self.tracks = OrderedDict()

    def focal_px(self, zoom):
        return self.half_w / (self.tan_half_hfov / zoom)

    def estimate(self, track_id, box, zoom=1.0):
        """Range in studs to the target in `box` (x1, y1, x2, y2, capture-window px)."""
        x1, y1, x2, y2 = box[:4].tolist() if hasattr(box, "tolist") else box[:4]
        x2 = max(x2, x1 + 1.0)
        y2 = max(y2, y1 + 1.0)
        f = self.focal_px(zoom)
        aw = math.atan((x2 - self.cx) / f) - math.atan((x1 - self.cx) / f)
        ah = math.atan((self.cy - y1) / f) - math.atan((self.cy - y2) / f)
        ox = math.atan(((x1 + x2) / 2 - self.cx) / f)
        oy = math.atan((self.cy - (y1 + y2) / 2) / f)
        law, lah = math.log(aw), math.log(ah)
        ratio = lah - law

        t = self._track(track_id)
        t.law[t.i], t.lah[t.i], t.ratio[t.i] = law, lah, ratio
        t.i = (t.i + 1) % self.window
        t.n = min(t.n + 1, self.window)
        if t.n == self.window:
            max_w, max_h, max_r = t.law.max(), t.lah.max(), t.ratio.max()
        else:
            max_w, max_h, max_r = t.law[:t.n].max(), t.lah[:t.n].max(), t.ratio[:t.n].max()

        z = self._z
        z[:N_FEATURES] = (ratio, abs(ox) * 4, oy * 4,
                          max_w - law, max_h - lah, max_h - max_w, max_r - ratio)
        y = float(np.outer(z, z).ravel() @ self._w2 @ z)
        log_d = y - math.log(2 * math.tan(aw / 2))

        t.log_d = log_d if t.log_d is None else self.alpha * log_d + (1 - self.alpha) * t.log_d
        return math.exp(t.log_d)

    def current(self, track_id):
        """Last smoothed range for a track without advancing it, or None if unseen."""
        t = self.tracks.get(track_id)
        return None if t is None or t.log_d is None else math.exp(t.log_d)

    def forget(self, track_id):
        self.tracks.pop(track_id, None)

    def _track(self, track_id):
        t = self.tracks.get(track_id)
        if t is None:
            t = self.tracks[track_id] = _Track(self.window)
            if len(self.tracks) > self.MAX_TRACKS:
                self.tracks.popitem(last=False)
        else:
            self.tracks.move_to_end(track_id)
        return t

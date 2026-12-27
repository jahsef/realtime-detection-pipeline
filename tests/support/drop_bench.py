"""Bake-off of distance estimators for the drop/lead math, on simulated target tracks.

    python -m tests.support.drop_bench

Single boxes can't separate "far" from "partly hidden" or "turned", but a track can:
over a few hundred ms the same target shows its full width at some point. So this runs
targets over time: moving in range and sideways, turning, changing pose, walking behind
low cover and peeking corners, with detector noise, through the posesim camera, the way
a tracked target is seen at 144 fps.

Every estimator is causal (only past and current frames). Learned ones are fit on tracks
from separate seeds, never the eval tracks. Two stress sets check robustness to the
body guess: bodies 15% narrower or wider than the priors assume, and doubled box noise.

Score: head-hit rate per frame (the drop + lead error caused by the distance error stays
inside half a head; see posesim.miss_px), broken down by what the target was doing.
"""

import argparse
import json
import math
import time

import numpy as np

from src.aimbot.data_parsing.distance import MODEL_PATH, poly_expand, poly_index
from tests.support import posesim as ps

FPS = 144
TRACK_S = 2.0
WINDOW_S = 0.4          # how far back the windowed estimators look
EMA_ALPHA = 0.15

POSE_P = {"standing": 0.35, "sprinting": 0.15, "crouched": 0.2, "prone": 0.1,
          "leaning": 0.1, "jumping": 0.1}


# --- tracks -------------------------------------------------------------------------

def make_tracks(cam, n, rng, *, scale=(1.0, 1.0, 1.0), noise=1.0):
    """n tracks. Each: boxes (T, 4) as the detector reports them, d (T,) true range,
    tag (T,) what was happening that frame. Frames the crop can't see are dropped."""
    T = int(FPS * TRACK_S)
    t = np.arange(T) / FPS
    poses = list(POSE_P)
    pose_p = np.array(list(POSE_P.values()))
    tracks = []
    while len(tracks) < n:
        d0 = math.exp(rng.uniform(*np.log(ps.D_RANGE)))
        d = np.clip(d0 + rng.uniform(-12, 12) * t, *ps.D_RANGE)
        yaw = rng.uniform(0, 2 * np.pi) + (rng.uniform(-np.pi, np.pi) if rng.uniform() < 0.5 else 0.0) * t

        # pose: switches ~0.6/s; a jump lasts 0.4 s then lands standing
        pose = np.empty(T, dtype=object)
        cur, i = rng.choice(poses, p=pose_p), 0
        while i < T:
            run = int(FPS * (0.4 if cur == "jumping" else rng.exponential(1 / 0.6)))
            pose[i:i + max(run, 1)] = cur
            i += max(run, 1)
            cur = "standing" if cur == "jumping" else rng.choice(poses, p=pose_p)

        # aim wanders a few degrees around the target; elevation fixed per track
        off = np.clip(rng.uniform(0, 8) + np.cumsum(rng.normal(0, 0.15, T)), 0, 15)
        odir = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(0, 0.02, T))
        pitch = np.full(T, np.radians(rng.uniform(-ps.PITCH_DEG, ps.PITCH_DEG)))

        boxes = np.empty((T, 4))
        for p in set(pose):
            m = pose == p
            boxes[m] = ps.project(cam, p, d[m], yaw[m], off[m], odir[m], pitch[m], scale)

        tag = np.array(["prone" if p == "prone" else "crouched" if p == "crouched"
                        else "jumping" if p == "jumping" else "upright" for p in pose], dtype=object)

        # occlusion events: ramp in, hold, ramp out
        def event():
            a, b = sorted(rng.uniform(0, TRACK_S, 2))
            ramp = np.clip(np.minimum(t - a, b - t) / 0.15, 0, 1)
            return ramp
        if rng.uniform() < 0.35:
            frac = event() * rng.uniform(0.2, 0.65)
            boxes = _cut(boxes, frac, "bottom")
            tag[frac > 0.05] = "cover"
        if rng.uniform() < 0.35:
            frac = event() * rng.uniform(0.15, 0.55)
            boxes = _cut(boxes, frac, "left" if rng.uniform() < 0.5 else "right")
            tag[frac > 0.05] = "peek"

        clipped = ~ps.inside_crop(cam, boxes)
        boxes = ps.clip_to_crop(cam, boxes)
        tag[clipped] = "crop edge"
        boxes = _jitter(boxes, rng, noise)
        seen = ((boxes[:, 2] - boxes[:, 0]) >= 4) & ((boxes[:, 3] - boxes[:, 1]) >= 4)
        if seen.sum() < T // 2:
            continue
        tracks.append({"boxes": boxes[seen], "d": d[seen], "tag": tag[seen]})
    return tracks


def _cut(boxes, frac, side):
    b = boxes.copy()
    if side == "bottom":
        b[:, 3] -= (b[:, 3] - b[:, 1]) * frac
    elif side == "left":
        b[:, 0] += (b[:, 2] - b[:, 0]) * frac
    else:
        b[:, 2] -= (b[:, 2] - b[:, 0]) * frac
    return b


def _jitter(boxes, rng, scale):
    """Detector noise, correlated frame to frame the way a tracker's boxes are."""
    T = len(boxes)
    w = (boxes[:, 2] - boxes[:, 0])[:, None]
    h = (boxes[:, 3] - boxes[:, 1])[:, None]
    e = rng.normal(size=(T, 4))
    for i in range(1, T):              # AR(1): about half the error carries over
        e[i] = 0.5 * e[i - 1] + 0.87 * e[i]
    b = boxes.copy()
    b[:, [0, 2]] += e[:, [0, 2]] * (0.03 * w + 0.5) * scale
    b[:, [1, 3]] += e[:, [1, 3]] * (0.03 * h + 0.5) * scale
    b[:, 2] = np.maximum(b[:, 2], b[:, 0] + 1)
    b[:, 3] = np.maximum(b[:, 3], b[:, 1] + 1)
    return b


# --- measurements -------------------------------------------------------------------

def angles(cam, boxes):
    """Angular width/height through the real camera, plus the box's angular offset."""
    h_scr, w_scr = cam.screen_hw
    f = cam.focal_px
    aw = np.arctan((boxes[:, 2] - w_scr / 2) / f) - np.arctan((boxes[:, 0] - w_scr / 2) / f)
    ah = np.arctan((h_scr / 2 - boxes[:, 1]) / f) - np.arctan((h_scr / 2 - boxes[:, 3]) / f)
    ox = np.arctan(((boxes[:, 0] + boxes[:, 2]) / 2 - w_scr / 2) / f)
    oy = np.arctan((h_scr / 2 - (boxes[:, 1] + boxes[:, 3]) / 2) / f)
    return aw, ah, ox, oy


# the hand-built width model src used before the ridge, kept here as a baseline
OLD_H, OLD_W, OLD_MIN_W = 5.0, 3.5, 2.0


def width_model(ts, aw, ah):
    """Old width model: assume 3.5 studs wide, narrowed toward 2.0 when the box is
    taller than side-on proportions."""
    real_w = np.full(np.shape(aw), OLD_W)
    ratio = ah / aw
    facing = ratio > OLD_H / OLD_W
    real_w[facing] = np.clip(OLD_H / ratio[facing], OLD_MIN_W, OLD_W)
    return real_w / (2 * np.tan(aw / 2))


def old_src(ts, cam, boxes):
    """The old src path exactly: width model on size / (screen px / fov) angles."""
    eff_v = 2 * np.arctan(np.tan(ts.vfov_rad / 2) / ts.zoom)
    eff_h = 2 * np.arctan(np.tan(ts.hfov_rad / 2) / ts.zoom)
    aw = (boxes[:, 2] - boxes[:, 0]) / (ts.screen_width / eff_h)
    ah = (boxes[:, 3] - boxes[:, 1]) / (ts.screen_height / eff_v)
    return np.maximum(width_model(ts, aw, ah), ts.MIN_DISTANCE / ts.DISTANCE_CALIBRATION_FACTOR)


def causal_window(x, n, fn):
    """fn over x[max(0, i-n+1) : i+1] for every i, vectorized."""
    pad = np.concatenate([np.full(n - 1, np.nan), x])
    win = np.lib.stride_tricks.sliding_window_view(pad, n)
    return fn(win, axis=1)


def ema(x, alpha):
    out = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc = alpha * v + (1 - alpha) * acc
        out[i] = acc
    return out


def features(cam, boxes):
    """Scale-free per-frame features for the learned models. Range cancels out of all
    of them, so a model learns body shape, not distances."""
    n = int(WINDOW_S * FPS)
    aw, ah, ox, oy = angles(cam, boxes)
    law, lah = np.log(aw), np.log(ah)
    max_w = causal_window(law, n, np.nanmax)
    max_h = causal_window(lah, n, np.nanmax)
    static = np.stack([lah - law, np.abs(ox) * 4, oy * 4], 1)
    window = np.stack([max_w - law, max_h - lah, max_h - max_w,
                       causal_window(lah - law, n, np.nanmax) - (lah - law)], 1)
    return aw, static, window


# --- learned models -----------------------------------------------------------------

class Ridge:
    """Ridge regression on degree-3 polynomial features, expanded exactly the way
    src.aimbot.data_parsing.distance does at runtime."""
    def fit(self, x, y, lam=1e-3):
        self.index = poly_index(n_features=x.shape[1])
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        p = poly_expand((x - self.mu) / self.sd, self.index)
        self.w = np.linalg.solve(p.T @ p + lam * len(p) * np.eye(p.shape[1]), p.T @ y)
        return self

    def __call__(self, x):
        return poly_expand((x - self.mu) / self.sd, self.index) @ self.w


class MLP:
    """2x64 tanh MLP, fit with torch on CPU, run in numpy (two matmuls a frame)."""
    def fit(self, x, y, steps=3000, seed=0):
        import torch
        torch.manual_seed(seed)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        xt = torch.tensor((x - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)[:, None]
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.Tanh(),
                                  torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            i = torch.randint(0, len(xt), (2048,), generator=g)
            loss = torch.nn.functional.smooth_l1_loss(net(xt[i]), yt[i], beta=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.layers = [(m.weight.detach().numpy().T, m.bias.detach().numpy())
                       for m in net if isinstance(m, torch.nn.Linear)]
        return self

    def __call__(self, x):
        h = (x - self.mu) / self.sd
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        return h[:, 0]


def training_set(cams, rng, n_tracks):
    """Target: log of the effective width in studs, d * 2 tan(aw / 2). Range never
    enters the inputs, so a model can't shortcut by memorising distances."""
    xs, xw, ys = [], [], []
    for cam in cams:
        for tr in make_tracks(cam, n_tracks // len(cams), rng):
            aw, s, w = features(cam, tr["boxes"])
            xs.append(s)
            xw.append(np.concatenate([s, w], 1))
            ys.append(np.log(tr["d"] * 2 * np.tan(aw / 2)))
    return np.concatenate(xs), np.concatenate(xw), np.concatenate(ys)


# what the shipped model is fit on: both common screens, hip fire and ADS zoom
EXPORT_CAMS = [((1080, 1920), 1.0), ((1080, 1920), 1.3), ((1440, 2560), 1.0), ((1440, 2560), 1.3)]
EXPORT_SEED = 2000
EXPORT_TRACKS = 1200


def export_ridge(path=MODEL_PATH):
    """Fit the window ridge on EXPORT_CAMS and write the weights src loads."""
    cams = [ps.Camera(hw, zoom=z) for hw, z in EXPORT_CAMS]
    _, xw, y = training_set(cams, np.random.default_rng(EXPORT_SEED), EXPORT_TRACKS)
    m = Ridge().fit(xw, y)
    path.write_text(json.dumps({
        "about": "RidgeDistance weights. Regenerate: python -m tests.support.drop_bench --export",
        "trained_on": {"cams": EXPORT_CAMS, "seed": EXPORT_SEED, "tracks": EXPORT_TRACKS,
                       "frames": int(len(y)), "fps": FPS},
        "window_frames": int(WINDOW_S * FPS),
        "ema_alpha": EMA_ALPHA,
        "mu": m.mu.tolist(), "sd": m.sd.tolist(), "w": m.w.tolist(),
    }, indent=1))
    return m


def fit_models(cam, rng, n_tracks=600):
    xs, xw, y = training_set([cam], rng, n_tracks)
    return {
        "ridge": Ridge().fit(xs, y), "ridge+window": Ridge().fit(xw, y),
        "mlp": MLP().fit(xs, y), "mlp+window": MLP().fit(xw, y),
    }


# --- estimators: (ts, cam, track boxes) -> range per frame, causal ------------------

def build_estimators(models):
    n = int(WINDOW_S * FPS)

    def old(ts, cam, b):
        return old_src(ts, cam, b)

    def src(ts, cam, b):
        return ps.est_track(ts, cam, b)

    def pinhole(ts, cam, b):
        aw, ah, _, _ = angles(cam, b)
        return width_model(ts, aw, ah)

    def pinhole_ema(ts, cam, b):
        return np.exp(ema(np.log(pinhole(ts, cam, b)), EMA_ALPHA))

    def pinhole_min(ts, cam, b):
        """Occlusion only pushes the estimate out, so the window's lowest reading is
        the least hidden one. Noise pushes it in, hence the 20th percentile."""
        return causal_window(pinhole(ts, cam, b), n, lambda w, axis: np.nanpercentile(w, 20, axis=axis))

    def pinhole_maxsize(ts, cam, b):
        """Largest width and height seen in the window, through the width model."""
        aw, ah, _, _ = angles(cam, b)
        return width_model(ts, causal_window(aw, n, np.nanmax), causal_window(ah, n, np.nanmax))

    def learned(name, use_window, smooth=False):
        def f(ts, cam, b):
            aw, s, w = features(cam, b)
            x = np.concatenate([s, w], 1) if use_window else s
            d = np.exp(models[name](x)) / (2 * np.tan(aw / 2))
            return np.exp(ema(np.log(d), EMA_ALPHA)) if smooth else d
        return f

    return {
        "old width model": old,
        "pinhole": pinhole,
        "pinhole + ema": pinhole_ema,
        "pinhole + window p20": pinhole_min,
        "pinhole + window max size": pinhole_maxsize,
        "ridge": learned("ridge", False),
        "ridge + window": learned("ridge+window", True),
        "ridge + window + ema": learned("ridge+window", True, smooth=True),
        "mlp": learned("mlp", False),
        "mlp + window": learned("mlp+window", True),
        "mlp + window + ema": learned("mlp+window", True, smooth=True),
        "src (shipped ridge)": src,
    }


# --- eval ---------------------------------------------------------------------------

TAGS = ["upright", "crouched", "prone", "jumping", "cover", "peek", "crop edge"]


def evaluate(ts, cam, tracks, estimators):
    d = np.concatenate([tr["d"] for tr in tracks])
    tag = np.concatenate([tr["tag"] for tr in tracks])
    out = {}
    for name, est in estimators.items():
        e = np.concatenate([est(ts, cam, tr["boxes"]) for tr in tracks])
        hit = ps.miss_px(ts, cam, d, e) <= ps.head_half_px(cam, d)
        rel = np.abs(e / d - 1)
        jitter = np.concatenate([np.abs(np.diff(np.log(est(ts, cam, tr["boxes"])))) for tr in tracks])
        row = {"all": hit.mean(), "p90": np.quantile(rel, 0.9), "jit": np.median(jitter) * 100}
        row.update({t: hit[tag == t].mean() if (tag == t).any() else float("nan") for t in TAGS})
        out[name] = row
    return out


def print_table(title, res):
    cols = ["all"] + TAGS
    print(f"\n{title}")
    head = f"{'estimator':<28}" + "".join(f"{c:>10}" for c in cols) + f"{'p90 err':>9}{'jit %/f':>9}"
    print(head)
    print("-" * len(head))
    for name, r in res.items():
        print(f"{name:<28}" + "".join(f"{r[c]:>10.1%}" for c in cols)
              + f"{r['p90']:>9.1%}{r['jit']:>9.2f}")


def main(screen_hw=(1440, 2560), n_eval=300):
    from src.aimbot.data_parsing.targetselector import TargetSelector
    from tests.support.cfg import LIVE_CFG, default_cfg
    from tests.support.fakes import FakeFPS

    live = json.loads(LIVE_CFG.read_text())["targeting_settings"]
    cfg = default_cfg()
    cfg["targeting_settings"]["projectile_velocity"] = live["projectile_velocity"]
    zoom = live["zoom"]
    cam = ps.Camera(screen_hw, zoom=zoom)
    ts = TargetSelector(cfg=cfg, detection_window_dim=(ps.CAPTURE, ps.CAPTURE),
                        screen_hw=screen_hw, fps_tracker=FakeFPS())
    ts.zoom = zoom

    t0 = time.perf_counter()
    models = fit_models(cam, np.random.default_rng(1000))
    print(f"fit 4 models in {time.perf_counter() - t0:.1f} s  |  {screen_hw[1]}x{screen_hw[0]} "
          f"zoom {zoom}  v={ts.projectile_velocity:.0f}  {FPS} fps  window {WINDOW_S * 1000:.0f} ms")
    est = build_estimators(models)

    sets = {
        "held-out tracks": dict(),
        "stress: bodies 15% narrower": dict(scale=(0.85, 1.0, 0.85)),
        "stress: bodies 15% wider": dict(scale=(1.15, 1.0, 1.15)),
        "stress: 2x box noise": dict(noise=2.0),
    }
    for i, (title, kw) in enumerate(sets.items()):
        tracks = make_tracks(cam, n_eval, np.random.default_rng(i), **kw)
        print_table(f"{title}  ({sum(len(t['d']) for t in tracks)} frames)",
                    evaluate(ts, cam, tracks, est))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true",
                    help=f"fit the shipped ridge and write {MODEL_PATH.name}")
    if ap.parse_args().export:
        t0 = time.perf_counter()
        export_ridge()
        print(f"wrote {MODEL_PATH} in {time.perf_counter() - t0:.1f} s")
    else:
        main()

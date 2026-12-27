"""Closed-loop sim of the lead/drop aim loop. Sweeps the params in CONFIG and reports each
one's aggregate score per scenario.

    python -m scripts.sim_lead_stability

Error is always HIT error: px from the crosshair to where the target will be when a bullet
fired now lands. Sitting on the target is not the goal and is not measured.

Metrics, over the last `tail` of frames:

    hit_err_px      typical miss
    hit_worst_px    worst miss, the overshoot the rms averages away
    shake_px        px of mouse issued per frame. the shake itself
    divergence      hit_err(last tail) / hit_err(previous tail). >1 = getting worse
    reversals_100f  mouse direction reversals per 100 frames. chatter
    lead_px         px of lead added per frame. how hard lead pushes

Score = weighted mean of the raw metrics, per scenario. No normalisation, so it is mostly
px and lower is literally less error. G~ is the open-loop gain BASE_LEAD_SENS * fps * TOF;
>1 means a sustained error feeds back bigger than it arrived.
"""

import copy
import itertools
import math
import time

import matplotlib.pyplot as plt
import numpy as np

from src.aimbot.data_parsing.targetselector import RingBuffer2D, RSIDampener, TargetSelector
from src.aimbot.input.mousemover import MouseMover

CAPTURE = 640
CENTER = CAPTURE / 2
SCREEN_HW = (1440, 2560)

# swept params that live in the config dict rather than on TargetSelector
CFG_PARAMS = {
    "projectile_velocity": ("targeting_settings", "projectile_velocity"),
    "overall_sens": ("sensitivity_settings", "overall_sens"),
    "sens_scaling": ("sensitivity_settings", "sens_scaling"),
}


CONFIG = {
    # the aimbot settings TargetSelector and MouseMover need, copied here on purpose so a
    # run is reproducible from this file alone. the swept ones only matter for construction
    "aimbot": {
        "targeting_settings": {
            "target_cls_id": 0,
            "crosshair_cls_id": 2,
            "head_toggle": True,
            "predict_drop": True,
            "lead_target": True,
            "prioritize_oldest": True,
            "projectile_velocity": 1000.0,
            "base_head_offset": 0.12,
            "zoom": 1.2,
            "zoom_interpolation_frames": 69,
            "min_frames_to_target": 0,
        },
        "sensitivity_settings": {
            "max_deltas": 256,
            "overall_sens": 0.5,
            "sens_scaling": 0.05,
            "jitter_strength": 0.0,      # batched path requires these two at 0
            "overshoot_strength": 0.0,
            "overshoot_chance": 0.0,
        },
    },
    # frames stay sequential, so cuda pays ~1440 launches whatever the batch. flat at ~10 s
    # from 225 to 22500 lanes; cpu is 0.36 -> 16.6 s. auto = cuda past the crossover
    "backend": "auto",
    "cuda_min_lanes": 20000,
    # single   = one param off its pin at a time.         sum(n)
    # pairwise = outer product of each PAIR, rest pinned. (sum(n)^2-sum(n^2))/2
    # grid     = outer product of everything.             prod(n)
    # curves are the marginal: mean score over every combo that varies that param
    "mode": "grid",
    "chunk_lanes": 50000,     # lanes per batch. caps trace memory
    "check_agreement": 5,     # lanes re-run through the real TargetSelector to catch drift
    "agreement_rtol": 0.08,

    # --- world ---------------------------------------------------------------
    "frames": 1440,
    "fps": 144.0,
    "noise_px": 2.0,          # detector box-corner jitter std. 0 just settles the deadband
    "seed": 0,
    "box_w": 16,
    "box_h": 32,
    "settle_zoom": True,      # start fully zoomed instead of simulating the ADS ramp
    "tail": 0.4,              # fraction of frames scored, measured from the end

    # --- sweeps --------------------------------------------------------------
    # every param must be listed. one-element list = pinned. single/pairwise pin the params
    # they are not varying to the FIRST value here
    # keys are the real names: cfg keys, or the TargetSelector attribute they set
    "sweeps": {
        "projectile_velocity":     [1000],
        "overall_sens":            [0.65],
        "sens_scaling":            [0.05],
        "BASE_LEAD_SENS":          [0.36, 0.40, 0.44, 0.48, 0.52, 0.56, 0.60],
        "LEAD_SENS_EMA_ALPHA":     [0.20, 0.25, 0.32, 0.40, 0.48, 0.55, 0.70],
        "WMA_VELOCITY_THRESHOLD":  [12, 15, 18, 21, 24, 27, 30],
        "MOVEMENT_BUFFER_LENGTH":  [64],
        "WMA_WINDOW":              [8, 12, 16, 20, 24, 32, 48, 64],
        "rsi_dampener_k":          [0.25, 0.5, 0.75, 1.0, 1.5],
    },

    # --- scenarios -----------------------------------------------------------
    # px/frame of target movement. Every scenario starts offset so the loop has to
    # converge first; the score window excludes that.
    "scenarios": {
        "still":       {"kind": "still",   "offset": 60.0},
        "strafe_slow": {"kind": "strafe",  "offset": 60.0, "speed": 1.0},
        "strafe_fast": {"kind": "strafe",  "offset": 60.0, "speed": 4.0},
        "reverse":     {"kind": "reverse", "offset": 0.0,  "speed": 3.0, "period": 60},
        "sine":        {"kind": "sine",    "amp": 80.0, "period": 90},
    },

    # --- aggregate score -----------------------------------------------------
    # weighted mean of the raw metrics, no normalisation. weights are relative, they need
    # not sum to 1. hit_err_px is computed and reported but not weighted here
    "weights": {
        "hit_err_px":     1.5,   # typical miss distance
        "hit_worst_px":   2.5,   # worst miss, the overshoot rms hides
        "shake_px":       0.5,   # px of mouse issued per frame — the shake itself
        "divergence":     32,     # error growing over the run
        "reversals_100f": 1.0,   # mouse direction reversals — chatter
        "lead_px":        0.2,   # how hard lead pushes. low weight on purpose: pushing hard
                                 # is only bad if it costs one of the above
    },
}


# --- scenarios ---------------------------------------------------------------

def make_path(spec):
    """spec -> path(frame) giving target (x, y) in world coords."""
    kind = spec["kind"]
    off = spec.get("offset", 0.0)
    if kind == "still":
        return lambda f: (CENTER + off, CENTER)
    if kind == "strafe":
        v = spec["speed"]
        return lambda f: (CENTER + off + v * f, CENTER)
    if kind == "sine":
        amp, per = spec["amp"], spec["period"]
        return lambda f: (CENTER + off + amp * math.sin(2 * math.pi * f / per), CENTER)
    if kind == "reverse":
        # constant speed, direction flips every `period`. worst case for momentum: the
        # buffer is still full of the old direction when the target turns.
        v, per = spec["speed"], spec["period"]

        def path(f):
            leg, rem = divmod(f, per)
            x = sum(v * per * (-1) ** i for i in range(leg))
            return (CENTER + off + x + v * rem * (-1) ** leg, CENTER)
        return path
    raise ValueError(f"unknown scenario kind {kind!r}")


# --- simulation --------------------------------------------------------------

class FakeFPS:
    def __init__(self, fps):
        self.fps = fps

    def get_fps(self):
        return self.fps


def wma_weights(n):
    """[n, n-1, ..., 1] normalised — how TargetSelector.__init__ builds _wma_w (stored reversed there)."""
    w = np.arange(n, 0, -1, dtype=np.float64)
    return w / w.sum()


def build_selector(cfg, tune):
    """TargetSelector with the swept constants applied over its own class defaults."""
    ts = TargetSelector(cfg, (CAPTURE, CAPTURE), SCREEN_HW, FakeFPS(tune["fps"]))
    if "BASE_LEAD_SENS" in tune:
        ts.BASE_LEAD_SENS = tune["BASE_LEAD_SENS"]
        ts._lead_sens_ema = tune["BASE_LEAD_SENS"]     # __init__ seeds this from BASE
    if "LEAD_SENS_EMA_ALPHA" in tune:
        ts.LEAD_SENS_EMA_ALPHA = tune["LEAD_SENS_EMA_ALPHA"]
    if "WMA_VELOCITY_THRESHOLD" in tune:
        ts.WMA_VELOCITY_THRESHOLD = tune["WMA_VELOCITY_THRESHOLD"]
    if "MOVEMENT_BUFFER_LENGTH" in tune or "WMA_WINDOW" in tune:
        ring = int(tune.get("MOVEMENT_BUFFER_LENGTH", ts.MOVEMENT_BUFFER_LENGTH))
        wmaw = min(int(tune.get("WMA_WINDOW", ts.WMA_WINDOW)), ring)
        ts.MOVEMENT_BUFFER_LENGTH, ts.WMA_WINDOW = ring, wmaw
        ts.buffer = RingBuffer2D(ring)
        ts._wma_w = wma_weights(wmaw)[::-1].copy()  # applied to the newest wmaw rows, oldest first
    if "rsi_dampener_k" in tune:
        ts.rsi_dampener = RSIDampener(periods=tuple(ts_periods(ts)),
                                      k=tune["rsi_dampener_k"])
    return ts


def ts_periods(ts):
    return [c.period for c in ts.rsi_dampener._channels]


def simulate(cfg, path, tune, world):
    """One closed-loop run through the real TargetSelector. Returns per-frame arrays."""
    ts = build_selector(cfg, tune)
    s = cfg['sensitivity_settings']
    mover = MouseMover(s['overall_sens'], s['sens_scaling'], s['max_deltas'],
                       s['jitter_strength'], s['overshoot_strength'], s['overshoot_chance'])

    if world["settle_zoom"]:
        for _ in range(ts.zoom_interpolation_frames + 1):
            ts.update_zoom_interpolation()

    lead_seen = [0.0]
    real_lead = ts.lead_target

    def spy(predicted_bullet_travel_time, unscaled_deltas, target_id, track_age=0):
        out = real_lead(predicted_bullet_travel_time, unscaled_deltas, target_id, track_age)
        lead_seen[0] = out[0]
        return out
    ts.lead_target = spy

    bw, bh = world["box_w"], world["box_h"]
    fps = tune["fps"]
    min_age = cfg['targeting_settings']['min_frames_to_target']
    rng = np.random.default_rng(world["seed"])
    view = np.zeros(2)
    lead, moved, hit = [], [], []

    for f in range(world["frames"]):
        if not world["settle_zoom"]:
            ts.update_zoom_interpolation()
        wx, wy = path(f)
        j = rng.normal(0.0, world["noise_px"], 4) if world["noise_px"] else np.zeros(4)
        x, y = wx - view[0], wy - view[1]
        det = np.array([[x - bw / 2 + j[0], y - bh / 2 + j[1],
                         x + bw / 2 + j[2], y + bh / 2 + j[3],
                         1, 0.9, 0, 0, 0, f]], dtype=np.float32)
        if (det[0, 9] - det[0, 8]) < min_age:
            ts.update_movement_buffer((0, 0))
            continue

        lead_seen[0] = 0.0
        raw = ts.get_deltas(det)
        if raw != (0, 0):
            hx, hy = mover._shape_delta(raw[0], raw[1])
            step = round(hx)
            view += (step, round(hy))
            moved.append(float(step))
        else:
            moved.append(0.0)
        lead.append(lead_seen[0])

        # where the target will be when a bullet fired now arrives, against the crosshair
        # as it points after this frame's move
        tof = 0.0
        if ts.predict_drop:
            # the range get_deltas just used for this track (track id 1), not a new reading
            d = max(ts.MIN_DISTANCE,
                    ts.distance.current(1) * ts.DISTANCE_CALIBRATION_FACTOR)
            tof = ts._calculate_travel_time(d)
        fx, _ = path(f + int(round(tof * fps)))
        hit.append(fx - view[0] - CENTER)

        ts.update_movement_buffer(raw)

    return tuple(np.array(a or [0.0]) for a in (hit, lead, moved))


# --- batched port -------------------------------------------------------------
# Vectorised copy of TargetSelector's per-frame math, one lane per sim. Second copy of the
# shipped code, so it can drift — check_agreement is what catches that.

def get_backend(name, lanes=0, min_lanes=0):
    if name == "auto":
        name = "cuda" if lanes >= min_lanes else "cpu"
    if name == "cuda":
        try:
            import cupy as cp
            cp.cuda.runtime.getDeviceCount()
            return cp, "cuda"
        except Exception as e:
            print(f"cupy unavailable ({type(e).__name__}), falling back to numpy")
    return np, "cpu"


class Batch:
    """Per-lane state + the vectorised step. Lanes differ only in the swept params."""

    def __init__(self, probe, cfg, lanes, world, xp):
        self.xp = xp
        B = len(lanes)
        self.B = B
        col = lambda k: xp.asarray([ln[k] for ln in lanes], dtype=xp.float64)
        self.proj_v = col("projectile_velocity")
        self.sens = col("overall_sens")
        self.sens_scaling = col("sens_scaling")
        self.lead_sens = col("BASE_LEAD_SENS")
        self.ema_alpha = col("LEAD_SENS_EMA_ALPHA")
        self.wma_thresh = col("WMA_VELOCITY_THRESHOLD")
        self.rsi_k = col("rsi_dampener_k")[:, None]
        self.scen = xp.asarray([ln["scenario"] for ln in lanes])

        t = cfg['targeting_settings']
        s = cfg['sensitivity_settings']
        if s['jitter_strength'] or s['overshoot_chance']:
            raise NotImplementedError(
                "batched path assumes jitter_strength and overshoot_chance are 0; they use "
                "python's random module per call and would need a per-lane stream")
        self.head_toggle, self.head_off = t['head_toggle'], t['base_head_offset']
        self.predict_drop = t['predict_drop']
        self.lead_on = t['lead_target']
        self.max_deltas = s['max_deltas']

        # lanes can differ in buffer length, so the ring is sized to the longest and each
        # lane gets weights zero-padded past its own N. a short lane simply never reads the
        # older slots, and the WMA is normalised over its own N either way.
        ring = np.array([int(ln["MOVEMENT_BUFFER_LENGTH"]) for ln in lanes])
        wmaw = np.minimum([int(ln["WMA_WINDOW"]) for ln in lanes], ring)
        self.N = int(ring.max())
        W = np.zeros((B, self.N))
        for n in np.unique(wmaw):
            W[wmaw == n, :n] = wma_weights(n)
        self.W = xp.asarray(W)
        self.warmup = probe.LEAD_AGE_WARMUP_FRAMES
        self.G = probe.GRAVITY
        self.calib, self.min_dist = probe.DISTANCE_CALIBRATION_FACTOR, probe.MIN_DISTANCE
        # RidgeDistance, batched over lanes: same weights, per-lane history and smoothing
        rd = probe.distance
        self.rd_w2 = xp.asarray(rd._w2)
        self.rd_win, self.rd_alpha = rd.window, rd.alpha
        self.rd_half_w, self.rd_tan = rd.half_w, rd.tan_half_hfov
        self.rd_hist = xp.full((B, 3, rd.window), -xp.inf)   # log aw, log ah, ratio
        self.rd_i = 0
        self.rd_logd = None
        self.hfov, self.vfov = probe.hfov_rad, probe.vfov_rad
        self.sh, self.sw = probe.screen_height, probe.screen_width
        self.cx, self.cy = probe.detection_window_center
        self.periods = xp.asarray([c.period for c in probe.rsi_dampener._channels],
                                  dtype=xp.float64)

        self.buf = xp.zeros((B, self.N, 2))
        self.idx = 0
        self.view = xp.zeros((B, 2))
        self.ema = self.lead_sens.copy()          # __init__ seeds the EMA from BASE
        self.prev_mag = None
        self.avg_gain = xp.zeros((B, len(self.periods)))
        self.avg_loss = xp.zeros((B, len(self.periods)))
        self.fps = col("fps")
        self.bw, self.bh = world["box_w"], world["box_h"]

    # --- ported pieces --------------------------------------------------------

    def _distance(self, x1, y1, x2, y2, zoom):
        """RidgeDistance.estimate for every lane at once (one track per lane)."""
        xp = self.xp
        eff_v = 2 * math.atan(math.tan(self.vfov / 2) / zoom)
        f = self.rd_half_w / (self.rd_tan / zoom)
        x2 = xp.maximum(x2, x1 + 1.0)
        y2 = xp.maximum(y2, y1 + 1.0)
        aw = xp.arctan((x2 - self.cx) / f) - xp.arctan((x1 - self.cx) / f)
        ah = xp.arctan((self.cy - y1) / f) - xp.arctan((self.cy - y2) / f)
        ox = xp.arctan(((x1 + x2) / 2 - self.cx) / f)
        oy = xp.arctan((self.cy - (y1 + y2) / 2) / f)
        law, lah = xp.log(aw), xp.log(ah)
        ratio = lah - law
        self.rd_hist[:, 0, self.rd_i] = law
        self.rd_hist[:, 1, self.rd_i] = lah
        self.rd_hist[:, 2, self.rd_i] = ratio
        self.rd_i = (self.rd_i + 1) % self.rd_win
        mx = self.rd_hist.max(axis=2)
        z = xp.stack([ratio, xp.abs(ox) * 4, oy * 4, mx[:, 0] - law, mx[:, 1] - lah,
                      mx[:, 1] - mx[:, 0], mx[:, 2] - ratio, xp.ones_like(law)], 1)
        y = ((z[:, :, None] * z[:, None, :]).reshape(len(z), -1) @ self.rd_w2 * z).sum(1)
        log_d = y - xp.log(2 * xp.tan(aw / 2))
        self.rd_logd = log_d if self.rd_logd is None else (
            self.rd_alpha * log_d + (1 - self.rd_alpha) * self.rd_logd)
        return xp.maximum(self.min_dist, xp.exp(self.rd_logd) * self.calib), eff_v

    def _rsi(self, dx, dy):
        """RSIDampener.update, batched. Returns (B,) factor."""
        xp = self.xp
        mag = xp.hypot(dx, dy)
        if self.prev_mag is None:                 # first frame: every channel returns None
            self.prev_mag = mag
            return xp.ones(self.B)
        change = mag - self.prev_mag
        self.prev_mag = mag
        gain = xp.maximum(change, 0.0)[:, None]
        loss = xp.maximum(-change, 0.0)[:, None]
        p = self.periods
        self.avg_gain = (self.avg_gain * (p - 1) + gain) / p
        self.avg_loss = (self.avg_loss * (p - 1) + loss) / p
        valid = self.avg_loss != 0
        rs = self.avg_gain / xp.where(valid, self.avg_loss, 1.0)
        rsi = 100 - 100 / (1 + rs)
        factor = 1 - xp.exp(-self.rsi_k * xp.sqrt(xp.abs(rsi - 50) / 50))
        n = valid.sum(axis=1)
        rms = xp.sqrt((factor ** 2 * valid).sum(axis=1) / xp.maximum(n, 1))
        return xp.where(n > 0, xp.maximum(0.33, rms), 1.0)

    def _clamped_deltas(self, ax, ay):
        """_get_deltas: round, or (0,0) if either axis is out of range."""
        xp = self.xp
        dx, dy = ax - self.cx, ay - self.cy
        ok = (xp.abs(dx) < self.max_deltas) & (xp.abs(dy) < self.max_deltas)
        return xp.where(ok, xp.round(dx), 0.0), xp.where(ok, xp.round(dy), 0.0)

    def _scale(self, d):
        blend = 1 - self.xp.exp(-(self.xp.abs(d) / self.max_deltas) * 8)
        return self.sens * d * (1.0 + (self.sens_scaling - 1.0) * blend)

    # --- one frame ------------------------------------------------------------

    def step(self, world_x, world_y, jitter, frame, zoom):
        """world_x/world_y: (n_scen, frames + lookahead) tables, gathered per lane here so
        no (B, frames) copy is ever materialised."""
        xp = self.xp
        F = world_x.shape[1]
        wx = world_x[self.scen, frame]
        wy = world_y[self.scen, frame]
        # float32 corners, matching the detection array. the pre-lead round is at that precision
        x = (wx - self.view[:, 0]).astype(xp.float32)
        y = (wy - self.view[:, 1]).astype(xp.float32)
        j = jitter.astype(xp.float32)
        x1, y1 = x - self.bw / 2 + j[0], y - self.bh / 2 + j[1]
        x2, y2 = x + self.bw / 2 + j[2], y + self.bh / 2 + j[3]
        w, h = x2 - x1, y2 - y1

        aim_x = (x1 + x2) / 2
        aim_y = (y1 + y2) / 2
        if self.head_toggle:
            aim_y = aim_y - h * np.float32(self.head_off)
        aim_x, aim_y = aim_x.astype(xp.float64), aim_y.astype(xp.float64)

        lead_x = xp.zeros(self.B)
        tof = xp.zeros(self.B)
        if self.predict_drop:
            dist, eff_v = self._distance(*(v.astype(xp.float64) for v in (x1, y1, x2, y2)), zoom)
            tof = dist / self.proj_v
            aim_y = aim_y - (0.5 * self.G * tof ** 2 / dist) * (self.sh / eff_v)
            if self.lead_on:
                udx, udy = self._clamped_deltas(aim_x, aim_y)
                lead_x, lead_y = self._lead(tof, udx, udy, frame)
                aim_x, aim_y = aim_x + lead_x, aim_y + lead_y

        rdx, rdy = self._clamped_deltas(aim_x, aim_y)
        moving = (rdx != 0) | (rdy != 0)
        step_x = xp.where(moving, xp.round(self._scale(rdx)), 0.0)
        step_y = xp.where(moving, xp.round(self._scale(rdy)), 0.0)
        self.view[:, 0] += step_x
        self.view[:, 1] += step_y

        self.buf[:, self.idx, 0] = rdx
        self.buf[:, self.idx, 1] = rdy
        self.idx = (self.idx + 1) % self.N

        # target position after the bullet's flight, vs the crosshair now
        ahead = xp.minimum(frame + xp.round(tof * self.fps).astype(xp.int64), F - 1)
        hit = world_x[self.scen, ahead] - self.view[:, 0] - CENTER
        return hit, lead_x, step_x

    def _lead(self, tof, udx, udy, frame):
        xp = self.xp
        # newest-first: slot (idx-1-i) holds the i-th newest sample
        order = (self.idx - 1 - xp.arange(self.N)) % self.N
        vx = (self.buf[:, order, 0] * self.W).sum(axis=1)
        vy = (self.buf[:, order, 1] * self.W).sum(axis=1)
        wma_factor = xp.clip(2.0 * (1.0 - xp.hypot(vx, vy) / self.wma_thresh), 0.25, 1.0)
        age = min(1.0, frame / self.warmup)
        raw = self.lead_sens * wma_factor * self._rsi(udx, udy) * age
        self.ema += self.ema_alpha * (raw - self.ema)
        return vx * self.fps * tof * self.ema, vy * self.fps * tof * self.ema


def simulate_batch(cfg, probe, lanes, world, scen_xy, xp):
    """All lanes, one frame loop. Returns (hit, lead, moved), each (B, frames) numpy."""
    b = Batch(probe, cfg, lanes, world, xp)
    F = world["frames"]
    world_x = xp.asarray(scen_xy[:, :, 0])          # (n_scen, F + lookahead)
    world_y = xp.asarray(scen_xy[:, :, 1])

    rng = np.random.default_rng(world["seed"])
    noise = (rng.normal(0.0, world["noise_px"], (F, 4)) if world["noise_px"]
             else np.zeros((F, 4)))
    noise = xp.asarray(noise)

    zoom = zoom_schedule(probe, world, F)
    out = [xp.empty((b.B, F)) for _ in range(3)]
    for f in range(F):
        vals = b.step(world_x, world_y, noise[f], f, zoom[f])
        for arr, v in zip(out, vals):
            arr[:, f] = v

    to_np = (lambda a: a.get()) if xp is not np else (lambda a: a)
    return tuple(to_np(a) for a in out)


def zoom_schedule(probe, world, frames):
    """Zoom per frame. Settled = constant; otherwise the same cubic ramp for every lane."""
    if world["settle_zoom"]:
        return [probe.final_zoom] * frames
    probe.reset_zoom()
    out = []
    for _ in range(frames):
        probe.update_zoom_interpolation()
        out.append(probe.zoom)
    return out


def metrics_batch(hit, lead, moved, tail):
    """Every error metric is hit error. Along axis 1, returns dict of (B,) arrays."""
    e = np.abs(hit)
    n = e.shape[1]
    k = max(4, int(n * tail))
    late = e[:, -k:]
    mid = e[:, -2 * k:-k] if n >= 2 * k else e[:, :max(1, n - k)]
    hit_rms = np.sqrt((late ** 2).mean(axis=1))
    prev_rms = np.sqrt((mid ** 2).mean(axis=1))
    m = moved[:, -k:]
    # sign changes between consecutive nonzero moves, via forward-fill of the last sign
    s = np.sign(m)
    src = np.maximum.accumulate(np.where(s != 0, np.arange(k), 0), axis=1)
    filled = np.take_along_axis(s, src, axis=1)
    good = filled != 0
    flips = ((filled[:, 1:] != filled[:, :-1]) & good[:, 1:] & good[:, :-1]).sum(axis=1)
    return {
        "hit_err_px": hit_rms,
        "hit_worst_px": late.max(axis=1),
        "shake_px": np.sqrt((m ** 2).mean(axis=1)),
        # only divergence is a penalty, so it floors at 1.0
        "divergence": np.where(prev_rms > 1e-9,
                               np.maximum(1.0, hit_rms / np.maximum(prev_rms, 1e-12)), 1.0),
        "reversals_100f": flips / k * 100.0,
        "lead_px": np.sqrt((lead ** 2).mean(axis=1)),
    }


def metrics(hit, lead, moved, tail):
    """Scalar-path metrics. Same numbers metrics_batch produces for one lane."""
    out = metrics_batch(hit[None], lead[None], moved[None], tail)
    return {k: float(v[0]) for k, v in out.items()}


def scalar_trace(base_cfg, lane, paths, world):
    """One lane through the real TargetSelector."""
    cfg = copy.deepcopy(base_cfg)
    for key, (section, name) in CFG_PARAMS.items():
        if key in lane:
            cfg[section][name] = lane[key]
    return simulate(cfg, paths[lane["scenario"]], lane, world)


def scalar_metrics(base_cfg, lane, paths, world, tail):
    """The reference check_agreement compares to."""
    return metrics(*scalar_trace(base_cfg, lane, paths, world), tail)


def check_agreement(base_cfg, lanes, batched, paths, world, scen_xy, probe, xp,
                    tail, n, rtol):
    """Re-run n spread-out lanes through the shipped code and compare metric by metric.

    A metric gap is only a port bug if the two disagree from the start. Past the stability
    cliff the loop is chaotic, so one ULP flipping a round() mid-run splits the traces and
    every later frame differs — that is physics, not a coding error. So on a mismatch this
    compares the raw traces and only fails when they diverge early.
    """
    if not n:
        return
    picks = np.linspace(0, len(lanes) - 1, n).astype(int)
    print(f"\nagreement check: {n} lanes vs the real TargetSelector (rtol {rtol})")
    worst = 0.0
    for i in picks:
        trace = scalar_trace(base_cfg, lanes[i], paths, world)
        ref = metrics(*trace, tail)
        got = {k: float(v[i]) for k, v in batched.items()}
        bad = []
        for k in ref:
            rel = abs(got[k] - ref[k]) / max(abs(ref[k]), 1e-9)
            worst = max(worst, rel)
            if rel > rtol:
                bad.append(f"{k} {ref[k]:.4f} vs {got[k]:.4f} ({rel:+.1%})")
        tag = "  ".join(f"{k}={lanes[i][k]:g}" for k in
                        ("BASE_LEAD_SENS", "LEAD_SENS_EMA_ALPHA", "MOVEMENT_BUFFER_LENGTH",
                         "rsi_dampener_k"))
        note = "  OK"
        if bad:
            hb = simulate_batch(base_cfg, probe, [lanes[i]], world, scen_xy, xp)[0][0]
            same = np.flatnonzero(np.abs(trace[0] - hb) > 1e-9)
            split = int(same[0]) if same.size else len(hb)
            frac = split / len(hb)
            note = ("  MISMATCH: " + "; ".join(bad)
                    + f"  [traces identical for {split}/{len(hb)} frames]")
            assert frac >= 0.5, (f"batched port disagrees with TargetSelector on lane {i} "
                                 f"from frame {split}: {bad}")
            note += " -> chaotic lane, not a port bug"
        print(f"  lane {i:>6}  scen {lanes[i]['scenario']}  {tag}{note}")
    print(f"  worst relative difference across all metrics: {worst:.2%}")


def report_best(combos, combo_scores, sweep_values, names):
    """Lowest-scoring combo, and the pseudo gradient of the score at that point.

    elasticity is the dimensionless one: % score per % param. near 0 means flat there and
    the setting barely matters; large means the optimum sits on a slope and is not a place
    to actually run.
    """
    mean = combo_scores.mean(axis=1)
    b = int(np.argmin(mean))
    best, s0 = combos[b][0], float(mean[b])
    params = list(sweep_values)
    index = {tuple(t[p] for p in params): i for i, (t, _) in enumerate(combos)}

    print(f"\nbest combo: score {s0:.3f}   "
          + "  ".join(f"{n} {s:.2f}" for n, s in zip(names, combo_scores[b])))
    for p in params:
        print(f"  {p:<26}{best[p]:g}")

    def neighbour(p, j):
        vals = sweep_values[p]
        if not 0 <= j < len(vals):
            return None, None
        key = [best[q] for q in params]
        key[params.index(p)] = vals[j]
        n = index.get(tuple(key))
        return (vals[j], float(mean[n])) if n is not None else (None, None)

    print(f"\npseudo gradient at that point   (c central, f forward, b backward)")
    print(f"  {'param':<26}{'value':>10}{'d score/d param':>18}{'elasticity':>13}{'':>4}")
    for p in params:
        i = sweep_values[p].index(best[p])
        (vlo, slo), (vhi, shi) = neighbour(p, i - 1), neighbour(p, i + 1)
        if vlo is not None and vhi is not None:
            g, how = (shi - slo) / (vhi - vlo), "c"
        elif vhi is not None:
            g, how = (shi - s0) / (vhi - best[p]), "f"
        elif vlo is not None:
            g, how = (s0 - slo) / (best[p] - vlo), "b"
        else:
            print(f"  {p:<26}{best[p]:>10g}{'pinned':>18}{'-':>13}{'':>4}")
            continue
        elast = g * best[p] / s0 if s0 else float("nan")
        print(f"  {p:<26}{best[p]:>10g}{g:>18.4f}{elast:>13.3f}{how:>4}")


def score(m, weights):
    """Weighted mean of the raw metrics. Mostly px, so lower is literally less error."""
    return sum(w * m[k] for k, w in weights.items()) / sum(weights.values())


# --- main --------------------------------------------------------------------

def main():
    conf = CONFIG
    base_cfg = conf["aimbot"]
    world = {k: conf[k] for k in
             ("frames", "fps", "noise_px", "seed", "box_w", "box_h", "settle_zoom")}
    names = list(conf["scenarios"])
    paths = [make_path(conf["scenarios"][n]) for n in names]
    tail, weights = conf["tail"], conf["weights"]

    probe = TargetSelector(base_cfg, (CAPTURE, CAPTURE), SCREEN_HW, FakeFPS(conf["fps"]))
    empty = [p for p, v in conf["sweeps"].items() if not v]
    if empty:
        raise ValueError(f"empty sweep list for {empty}; a one-element list pins the param")
    sweep_values = {p: sorted(v) for p, v in conf["sweeps"].items()}
    params = list(sweep_values)
    pinned = {p: v[0] for p, v in sweep_values.items()} | {"fps": conf["fps"]}

    c = probe.detection_window_center
    d = probe._calculate_distance(np.array([c[0] - conf["box_w"] / 2, c[1] - conf["box_h"] / 2,
                                            c[0] + conf["box_w"] / 2, c[1] + conf["box_h"] / 2, 0]))
    gains = [ls * conf["fps"] * (d / pv) for ls in sweep_values["BASE_LEAD_SENS"]
             for pv in sweep_values["projectile_velocity"]]
    # hit error looks ahead by the bullet's flight time, so the world tables
    # need frames beyond the run. 2x nominal distance is slack for the box jitter.
    lookahead = int(math.ceil(2.0 * d / min(sweep_values["projectile_velocity"])
                              * conf["fps"])) + 2
    print(f"box {conf['box_w']}x{conf['box_h']} -> {d:.0f} studs, "
          f"open-loop gain G~{min(gains):.2f}..{max(gains):.2f}, "
          f"bullet lookahead {lookahead} frames")
    print(f"{conf['frames']} frames x {len(paths)} scenarios, "
          f"noise {conf['noise_px']}px, scored over the last {tail:.0%}")

    mode = conf["mode"]
    if mode == "single":
        combos = [({**pinned, p: v}, frozenset((p,)))
                  for p in params for v in sweep_values[p]]
    elif mode == "pairwise":
        combos = []
        for i, a in enumerate(params):
            for b in params[i + 1:]:
                combos += [({**pinned, a: va, b: vb}, frozenset((a, b)))
                           for va in sweep_values[a] for vb in sweep_values[b]]
    elif mode == "grid":
        every = frozenset(params)
        combos = [({**pinned, **dict(zip(params, vs))}, every)
                  for vs in itertools.product(*(sweep_values[p] for p in params))]
    else:
        raise ValueError(f"unknown mode {mode!r}; use single, pairwise or grid")

    scen_xy = np.array([[p(f) for f in range(conf["frames"] + lookahead)] for p in paths])
    lanes = [{**tune, "scenario": s} for tune, _ in combos for s in range(len(paths))]

    xp, backend = get_backend(conf["backend"], len(lanes), conf["cuda_min_lanes"])
    chunk = min(conf["chunk_lanes"], len(lanes))
    print(f"mode {mode}: {len(combos):,} combos x {len(paths)} scenarios")
    print(f"backend {backend}: {len(lanes):,} lanes x {conf['frames']} frames = "
          f"{len(lanes) * conf['frames']:,} frame-steps, "
          f"{chunk:,}/chunk ({4 * chunk * conf['frames'] * 8 / 1e9:.2f} GB traces)")

    t0 = time.perf_counter()
    parts = []
    for i in range(0, len(lanes), chunk):
        parts.append(metrics_batch(
            *simulate_batch(base_cfg, probe, lanes[i:i + chunk], world, scen_xy, xp), tail))
        if len(lanes) > chunk:
            print(f"  {min(i + chunk, len(lanes)):,}/{len(lanes):,}  "
                  f"{time.perf_counter() - t0:.0f} s", end="\r")
    per_lane = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    print(f"         {time.perf_counter() - t0:.2f} s" + " " * 30)

    check_agreement(base_cfg, lanes, per_lane, paths, world, scen_xy, probe, xp, tail,
                    conf["check_agreement"], conf["agreement_rtol"])

    S = len(paths)
    per_scen = [[{k: float(v[c * S + s]) for k, v in per_lane.items()} for s in range(S)]
                for c in range(len(combos))]
    combo_scores = np.array([[score(per_scen[c][s], weights) for s in range(S)]
                             for c in range(len(combos))])

    results = {}
    for param, values in sweep_values.items():
        rows = []
        for v in values:
            sel = [c for c, (tune, varied) in enumerate(combos)
                   if param in varied and tune[param] == v]
            rows.append(combo_scores[sel].mean(axis=0) if sel else np.full(S, np.nan))
        results[param] = (values, np.array(rows))
        print(f"\n{param}")
        print(f"  {'value':>10}  " + "".join(f"{n:>12}" for n in names) + f"{'mean':>12}")
        for v, row in zip(values, results[param][1]):
            print(f"  {v:>10g}  " + "".join(f"{s:>12.3f}" for s in row)
                  + f"{row.mean():>12.3f}")

    report_best(combos, combo_scores, sweep_values, names)
    plot(results, conf)


LINE = "#2563eb"
GRID = "#d4d4d8"
INK = "#3f3f46"
MIN_Y_FRAC = 0.05      # smallest y-range, as a fraction of the score, so flat looks flat


def plot(results, conf):
    n = len(results)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (param, (values, table)) in zip(axes, results.items()):
        mean = table.mean(axis=1)
        ax.plot(values, mean, color=LINE, lw=2, marker="o", ms=5, zorder=3)
        # a flat curve must LOOK flat. without a floor on the span matplotlib zooms a
        # rounding-noise range to full height and an inert param reads as strong signal
        lo, hi = float(mean.min()), float(mean.max())
        floor = MIN_Y_FRAC * max(abs(lo + hi) / 2, 1e-9)
        if hi - lo < floor:
            mid = (hi + lo) / 2
            lo, hi = mid - floor / 2, mid + floor / 2
        pad = (hi - lo) * 0.08
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(param, color=INK, fontsize=11, pad=8)
        ax.set_xlabel("value", color=INK, fontsize=9)
        ax.set_ylabel("aggregate score", color=INK, fontsize=9)
        ax.grid(True, color=GRID, lw=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK, labelsize=8)

    for ax in axes[n:]:
        ax.set_visible(False)

    how = {"single": "one parameter varied at a time, rest pinned to their first value",
           "pairwise": "marginal, averaged over every pairing with the other params",
           "grid": "marginal, averaged over the full grid of the other params"}[conf["mode"]]
    fig.suptitle(f"aim-loop aggregate score, mean over scenarios: {how}\n"
                 f"weighted mean of the raw metrics, lower is better",
                 color=INK, fontsize=12)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

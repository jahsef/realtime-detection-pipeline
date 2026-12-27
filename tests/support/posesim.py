"""Pose / occlusion simulator for the distance estimator.

The estimator only ever sees a 2D box. This builds those boxes from a 3D target the way
the game would: articulated body parts, any yaw, a real pinhole camera (perspective,
off-axis stretch, zoom), the 640 capture crop, occluders and detector noise. Ground
truth is the straight-line range from the camera to the target's centre.

    python -m tests.support.posesim          # scoreboard: every scenario, both screens

Scope, on purpose:
  * targets within CONE_DEG of the aim direction. Distance only matters for the target
    being aimed at, and that one is near the crosshair.
  * 10 to 400 studs.
  * the body is a GUESS (BODY_* below: 5 tall, 2.0 wide head-on, 3.5 side-on with the
    gun out front). Nothing here is measured from the game; the shipped distance model is
    fit on this body, so this checks it against the geometry it was built for.
  * DISTANCE_CALIBRATION_FACTOR is taken as correct. Distances are compared before it is
    applied; pixel misses are computed after, the way get_deltas applies them.

Axes: x right, y up, z the way the target faces. Feet on y=0.
"""

import math
from dataclasses import dataclass

import numpy as np

CONE_DEG = 20.0
D_RANGE = (10.0, 400.0)
PITCH_DEG = 25.0        # camera looking up/down: elevation differences, stairs, roofs
CAPTURE = 640
HEAD_STUDS = 1.0
BODY_HEIGHT, BODY_WIDTH_HEAD_ON, BODY_WIDTH_SIDE_ON = 5.0, 2.0, 3.5   # standing, studs
STRAFE_STUDS_S = 16.0   # default walk speed, for the lead part of a miss

# (x0, x1, y0, y1, z0, z1) studs. Standing: legs 2 + torso 2 + head 1 = 5 tall, shoulders
# 2.0 wide, gun from the back of the body to 3.0 in front = 3.5 deep.
_ARMS = (-1.0, 1.0, 3.0, 3.6, 0.5, 1.5)
_GUN = (-0.15, 0.15, 3.1, 3.5, -0.5, 3.0)
POSES = {
    "standing": [
        (-1.0, 0.0, 0.0, 2.0, -0.5, 0.5), (0.0, 1.0, 0.0, 2.0, -0.5, 0.5),
        (-1.0, 1.0, 2.0, 4.0, -0.5, 0.5), (-0.5, 0.5, 4.0, 5.0, -0.5, 0.5),
        _ARMS, _GUN,
    ],
    "sprinting": [  # legs split front/back
        (-1.0, 0.0, 0.0, 2.0, 0.2, 1.2), (0.0, 1.0, 0.0, 2.0, -1.2, -0.2),
        (-1.0, 1.0, 2.0, 4.0, -0.5, 0.5), (-0.5, 0.5, 4.0, 5.0, -0.5, 0.5),
        _ARMS, _GUN,
    ],
    "jumping": [  # legs tucked up: 4 tall
        (-1.0, 1.0, 1.0, 2.0, -0.5, 1.0),
        (-1.0, 1.0, 2.0, 4.0, -0.5, 0.5), (-0.5, 0.5, 4.0, 5.0, -0.5, 0.5),
        _ARMS, _GUN,
    ],
    "leaning": [  # peek lean: upper body shifted 0.6 sideways
        (-1.0, 0.0, 0.0, 2.0, -0.5, 0.5), (0.0, 1.0, 0.0, 2.0, -0.5, 0.5),
        (-0.4, 1.6, 2.0, 4.0, -0.5, 0.5), (0.1, 1.1, 4.0, 5.0, -0.5, 0.5),
        (-0.4, 1.6, 3.0, 3.6, 0.5, 1.5), (0.45, 0.75, 3.1, 3.5, -0.5, 3.0),
    ],
    "crouched": [  # 3.5 tall, knees out front
        (-1.0, 1.0, 0.0, 1.5, -0.8, 0.8),
        (-1.0, 1.0, 1.5, 2.5, -0.5, 0.5), (-0.5, 0.5, 2.5, 3.5, -0.5, 0.5),
        (-1.0, 1.0, 1.9, 2.4, 0.5, 1.5), (-0.15, 0.15, 2.0, 2.4, -0.5, 3.0),
    ],
    "prone": [  # lying along z, 1.2 tall, elbows out
        (-1.0, 1.0, 0.0, 0.5, -3.5, -2.5),
        (-0.8, 0.8, 0.0, 0.8, -2.5, 1.0), (-0.5, 0.5, 0.2, 1.2, 1.0, 2.0),
        (-1.0, 1.0, 0.0, 0.6, 1.0, 2.5), (-0.15, 0.15, 0.3, 0.7, 1.5, 3.5),
    ],
}

_CORNER_IDX = np.array([[i, j, k] for i in (0, 1) for j in (2, 3) for k in (4, 5)])


def _corners(pose, scale=(1.0, 1.0, 1.0)):
    """(8K, 3) corners of every part, centred on the body's bounding box. scale
    stretches the body (x, y, z), for checking what happens when the guess is wrong."""
    b = np.asarray(POSES[pose], dtype=np.float64)          # (K, 6)
    c = b[:, _CORNER_IDX].reshape(-1, 3) * np.asarray(scale, dtype=np.float64)
    lo, hi = c.min(0), c.max(0)
    return c - (lo + hi) / 2


@dataclass
class Camera:
    """Square-pixel pinhole camera matching TargetSelector's FOV convention (horizontal
    FOV_DEGREES, tan-scaled zoom). Boxes come out in full-screen pixels."""
    screen_hw: tuple
    hfov_deg: float = 80.0
    zoom: float = 1.0

    @property
    def focal_px(self):
        return (self.screen_hw[1] / 2) / (math.tan(math.radians(self.hfov_deg) / 2) / self.zoom)

    @property
    def crop(self):
        """(x0, y0, x1, y1) of the centred capture window."""
        h, w = self.screen_hw
        return (w / 2 - CAPTURE / 2, h / 2 - CAPTURE / 2, w / 2 + CAPTURE / 2, h / 2 + CAPTURE / 2)

    def max_visible_deg(self):
        """Off-axis angle of the capture window's corner: the real cone limit."""
        return math.degrees(math.atan(math.hypot(CAPTURE / 2, CAPTURE / 2) / self.focal_px))


def project(cam, pose, dist, yaw, off_deg=0.0, off_dir=0.0, pitch=0.0, scale=(1.0, 1.0, 1.0)):
    """Exact screen boxes (N, 4) xyxy for N placements of one pose.

    dist   range from the camera to the body's centre, studs
    yaw    0 = facing the camera, pi/2 = side-on (rad)
    off_deg/off_dir  angle off the aim direction and which way (rad, 0 = right)
    pitch  camera pitch (rad, + = looking up)
    """
    dist, yaw, off, odir, pitch = np.broadcast_arrays(
        np.asarray(dist, float), np.asarray(yaw, float), np.radians(off_deg),
        np.asarray(off_dir, float), np.asarray(pitch, float))
    n = dist.size
    dist, yaw, off, odir, pitch = (a.reshape(n) for a in (dist, yaw, off, odir, pitch))

    fwd = np.stack([np.zeros(n), np.sin(pitch), np.cos(pitch)], 1)
    right = np.tile([1.0, 0.0, 0.0], (n, 1))
    up = np.stack([np.zeros(n), np.cos(pitch), -np.sin(pitch)], 1)
    ray = (np.cos(off)[:, None] * fwd
           + np.sin(off)[:, None] * (np.cos(odir)[:, None] * right + np.sin(odir)[:, None] * up))
    centre = ray * dist[:, None]

    # face back along the horizontal line of sight, then turn by yaw
    heading = np.arctan2(-centre[:, 0], -centre[:, 2]) + yaw
    c, s = np.cos(heading), np.sin(heading)
    pts = _corners(pose, scale)                                 # (P, 3)
    wx = c[:, None] * pts[None, :, 0] + s[:, None] * pts[None, :, 2]
    wz = -s[:, None] * pts[None, :, 0] + c[:, None] * pts[None, :, 2]
    world = np.stack([wx, np.broadcast_to(pts[:, 1], wx.shape), wz], 2) + centre[:, None, :]

    xc = np.einsum("npk,nk->np", world, right)
    yc = np.einsum("npk,nk->np", world, up)
    zc = np.einsum("npk,nk->np", world, fwd)
    f = cam.focal_px
    h, w = cam.screen_hw
    u = w / 2 + f * xc / zc
    v = h / 2 - f * yc / zc
    return np.stack([u.min(1), v.min(1), u.max(1), v.max(1)], 1)


def inside_crop(cam, boxes):
    x0, y0, x1, y1 = cam.crop
    return ((boxes[:, 0] >= x0) & (boxes[:, 1] >= y0)
            & (boxes[:, 2] <= x1) & (boxes[:, 3] <= y1))


def clipped_visible(cam, boxes, min_px=4.0):
    """Hangs off the capture window but enough of it is inside to be detected."""
    c = clip_to_crop(cam, boxes)
    big = ((c[:, 2] - c[:, 0]) >= min_px) & ((c[:, 3] - c[:, 1]) >= min_px)
    return big & ~inside_crop(cam, boxes)


def sample(cam, pose, n, rng, *, cone_deg=CONE_DEG, d_range=D_RANGE, yaw=None,
           pitch_deg=PITCH_DEG, visible="full"):
    """n random placements: log-uniform range, uniform over the cone's area, any yaw.
    visible="full" keeps placements wholly inside the capture window, "clipped" keeps
    only ones hanging off its edge (still detectable). Others are redrawn."""
    boxes, dists = [], []
    got = 0
    while got < n:
        m = 4 * (n - got) + 16
        d = np.exp(rng.uniform(*np.log(d_range), m))
        y = rng.uniform(0, 2 * np.pi, m) if yaw is None else np.full(m, yaw)
        off = cone_deg * np.sqrt(rng.uniform(0, 1, m))
        odir = rng.uniform(0, 2 * np.pi, m)
        pitch = np.radians(rng.uniform(-pitch_deg, pitch_deg, m))
        b = project(cam, pose, d, y, off, odir, pitch)
        keep = inside_crop(cam, b) if visible == "full" else clipped_visible(cam, b)
        boxes.append(b[keep])
        dists.append(d[keep])
        got += int(keep.sum())
    return np.concatenate(boxes)[:n], np.concatenate(dists)[:n]


# --- things that happen to a box --------------------------------------------------

def cut_bottom(boxes, frac):
    """Low wall / terrain: hides the bottom `frac` of the box."""
    b = boxes.copy()
    b[:, 3] -= (b[:, 3] - b[:, 1]) * frac
    return b


def cut_side(boxes, frac, rng):
    """Corner peek: hides `frac` of the width from a random side."""
    b = boxes.copy()
    cut = (b[:, 2] - b[:, 0]) * frac
    left = rng.uniform(size=len(b)) < 0.5
    b[left, 0] += cut[left]
    b[~left, 2] -= cut[~left]
    return b


def clip_to_crop(cam, boxes):
    """What the detector sees of a box hanging off the capture window."""
    x0, y0, x1, y1 = cam.crop
    b = boxes.copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(x0, x1)
    b[:, [1, 3]] = b[:, [1, 3]].clip(y0, y1)
    return b


def jitter(boxes, rng, rel=0.03, floor_px=0.5):
    """Detector noise: each edge off by N(0, rel * size + floor) px."""
    b = boxes.copy()
    w = (b[:, 2] - b[:, 0])[:, None]
    h = (b[:, 3] - b[:, 1])[:, None]
    sx = rel * w + floor_px
    sy = rel * h + floor_px
    b[:, [0, 2]] += rng.normal(size=(len(b), 2)) * sx
    b[:, [1, 3]] += rng.normal(size=(len(b), 2)) * sy
    b[:, 2] = np.maximum(b[:, 2], b[:, 0] + 1)
    b[:, 3] = np.maximum(b[:, 3], b[:, 1] + 1)
    return b


# --- estimators: (ts, cam, boxes) -> geometric range in studs, before calibration ---

def to_capture(cam, boxes):
    """Full-screen boxes -> capture-window coordinates, what src receives."""
    x0, y0, _, _ = cam.crop
    return boxes - np.array([x0, y0, x0, y0])


def est_src(ts, cam, boxes):
    """The shipped estimator (TargetSelector.distance), one fresh track per box: these
    are independent single sightings, so no history to lean on. Tracks over time are
    drop_bench's job."""
    from src.aimbot.data_parsing.distance import RidgeDistance
    rd = RidgeDistance(cam.screen_hw, ts.hfov_rad, (CAPTURE, CAPTURE))
    return np.array([rd.estimate(i, b, ts.zoom) for i, b in enumerate(to_capture(cam, boxes))])


def est_track(ts, cam, boxes, track_id=0):
    """The shipped estimator over consecutive frames of one track."""
    from src.aimbot.data_parsing.distance import RidgeDistance
    rd = RidgeDistance(cam.screen_hw, ts.hfov_rad, (CAPTURE, CAPTURE))
    return np.array([rd.estimate(track_id, b, ts.zoom) for b in to_capture(cam, boxes)])


ESTIMATORS = {"src": est_src}


# --- scoring ----------------------------------------------------------------------

def miss_px(ts, cam, d_true, d_est):
    """Aim error from the distance error alone, in px, the way get_deltas spends it:
    drop error + lead error for a target strafing at STRAFE_STUDS_S. Both run through
    the calibrated distance, as in src."""
    k = ts.DISTANCE_CALIBRATION_FACTOR
    dd = (d_est - d_true) * k
    v = ts.projectile_velocity
    eff_v = 2 * np.arctan(np.tan(ts.vfov_rad / 2) / ts.zoom)
    ppr = ts.screen_height / eff_v
    drop = 0.5 * ts.GRAVITY * ppr / v ** 2 * dd
    # lead px = screen speed * time of flight; screen speed of a strafer ~ S * f / d
    lead = STRAFE_STUDS_S * cam.focal_px / (d_true * k) * dd / v
    return np.abs(drop) + np.abs(lead)


def head_half_px(cam, d_true):
    return 0.5 * HEAD_STUDS * cam.focal_px / d_true


def score(ts, cam, d_true, d_est):
    rel = d_est / d_true - 1
    hit = miss_px(ts, cam, d_true, d_est) <= head_half_px(cam, d_true)
    return {
        "n": len(d_true),
        "bias": float(np.median(rel)),
        "med_abs": float(np.median(np.abs(rel))),
        "p90_abs": float(np.quantile(np.abs(rel), 0.9)),
        "head_hit": float(hit.mean()),
    }


# --- scenario catalogue -----------------------------------------------------------

def scenarios(cam, rng, n=1500):
    """name -> (boxes, d_true). Seeded, so the same rng gives the same catalogue."""
    out = {}
    for pose in POSES:
        out[f"clean/{pose}"] = sample(cam, pose, n, rng)
    out["clean/standing head-on"] = sample(cam, "standing", n, rng, yaw=0.0)
    out["clean/standing side-on"] = sample(cam, "standing", n, rng, yaw=np.pi / 2)
    out["clean/standing diagonal"] = sample(cam, "standing", n, rng, yaw=np.pi / 4)

    b, d = sample(cam, "standing", n, rng)
    out["noisy/standing"] = (jitter(b, rng), d)
    for frac in (0.3, 0.6):
        b, d = sample(cam, "standing", n, rng)
        out[f"cover/bottom {frac:.0%}"] = (cut_bottom(b, frac), d)
    for frac in (0.25, 0.5):
        b, d = sample(cam, "standing", n, rng)
        out[f"peek/side {frac:.0%}"] = (cut_side(b, frac, rng), d)
    b, d = sample(cam, "standing", n, rng, visible="clipped")
    out["edge/clipped by crop"] = (clip_to_crop(cam, b), d)
    return out


def scoreboard(screens=((1080, 1920), (1440, 2560)), seed=0):
    """Ballistics and ADS zoom come from config/cfg.json, so this scores your setup."""
    import json

    from src.aimbot.data_parsing.targetselector import TargetSelector
    from tests.support.cfg import LIVE_CFG, default_cfg
    from tests.support.fakes import FakeFPS

    cfg = default_cfg()
    live = json.loads(LIVE_CFG.read_text())["targeting_settings"]
    cfg["targeting_settings"]["projectile_velocity"] = live["projectile_velocity"]
    for hw, zoom in [(hw, z) for hw in screens for z in (1.0, live["zoom"])]:
        cam = Camera(hw, zoom=zoom)
        ts = TargetSelector(cfg=cfg, detection_window_dim=(CAPTURE, CAPTURE),
                            screen_hw=hw, fps_tracker=FakeFPS())
        ts.zoom = zoom
        rng = np.random.default_rng(seed)
        print(f"\n{hw[1]}x{hw[0]}  zoom {zoom}  cone {CONE_DEG:.0f} deg "
              f"(crop corner {cam.max_visible_deg():.1f} deg)  {D_RANGE[0]:.0f}-{D_RANGE[1]:.0f} studs  "
              f"v={ts.projectile_velocity:.0f}")
        names = list(ESTIMATORS)
        head = f"{'scenario':<26}" + "".join(
            f"{n + ' bias':>14}{n + ' p90':>13}{n + ' hit':>13}" for n in names)
        print(head)
        print("-" * len(head))
        for name, (boxes, d) in scenarios(cam, rng).items():
            row = f"{name:<26}"
            for est in ESTIMATORS.values():
                s = score(ts, cam, d, est(ts, cam, boxes))
                row += f"{s['bias']:>+14.1%}{s['p90_abs']:>13.1%}{s['head_hit']:>13.1%}"
            print(row)


if __name__ == "__main__":
    scoreboard()

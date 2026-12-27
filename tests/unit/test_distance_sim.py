"""The shipped distance estimator (RidgeDistance) against simulated 3D targets.

tests/support/posesim.py builds the boxes: six poses, any yaw, within 20 degrees of the
aim direction at 10 to 400 studs, low cover, corner peeks, crop-edge clipping and
detector noise, through a real pinhole camera. tests/support/drop_bench.py runs those
targets over time as tracks. The body is a guess, not measured from the game, and the
estimator was fit on it, so this guards the estimator against regressions on the
geometry it was built for.

Head hit = the drop + lead error caused by the distance error stays inside half a head.

  * the simulator's own geometry, since everything else trusts it
  * hard properties
  * ratchets: head-hit floors per track situation (how it actually runs, with history)
    and per single-sighting scenario (a track's first frame). A change may raise these,
    never lower them. After a real improvement, raise the floor to the new number.

    python -m tests.support.posesim       # single-sighting scoreboard, live ballistics
    python -m tests.support.drop_bench    # every estimator tried, over tracks
"""

import math

import numpy as np
import pytest

from src.aimbot.data_parsing.targetselector import TargetSelector
from tests.support import drop_bench as db
from tests.support import posesim as ps
from tests.support.fakes import FakeFPS

SCREENS = [(1080, 1920), (1440, 2560)]
TRACK_ZOOM = 1.3     # ADS, where drop matters
N_TRACKS = 80

# test cfg ballistics (projectile_velocity 2870), seed 0. Measured minus about a point.
TRACK_FLOORS = {
    (1080, 1920): {"all": 0.97, "upright": 0.99, "crouched": 0.95, "prone": 0.99,
                   "jumping": 0.98, "cover": 0.88, "peek": 0.91, "crop edge": 0.99},
    (1440, 2560): {"all": 0.96, "upright": 0.99, "crouched": 0.91, "prone": 0.99,
                   "jumping": 0.98, "cover": 0.88, "peek": 0.89, "crop edge": 0.99},
}
SIGHTING_FLOORS = {
    (1080, 1920): {
        "clean/standing": 0.97, "clean/sprinting": 0.97, "clean/jumping": 0.92,
        "clean/leaning": 0.98, "clean/crouched": 0.88, "clean/prone": 0.85,
        "clean/standing head-on": 0.91, "clean/standing side-on": 0.98,
        "clean/standing diagonal": 0.98, "noisy/standing": 0.97,
        "cover/bottom 30%": 0.87, "cover/bottom 60%": 0.70,
        "peek/side 25%": 0.94, "peek/side 50%": 0.92, "edge/clipped by crop": 0.95,
    },
    (1440, 2560): {
        "clean/standing": 0.98, "clean/sprinting": 0.98, "clean/jumping": 0.93,
        "clean/leaning": 0.98, "clean/crouched": 0.90, "clean/prone": 0.87,
        "clean/standing head-on": 0.95, "clean/standing side-on": 0.99,
        "clean/standing diagonal": 0.98, "noisy/standing": 0.98,
        "cover/bottom 30%": 0.87, "cover/bottom 60%": 0.69,
        "peek/side 25%": 0.96, "peek/side 50%": 0.95, "edge/clipped by crop": 0.94,
    },
}


def make_ts(cfg, hw, zoom=1.0):
    ts = TargetSelector(cfg=cfg, detection_window_dim=(ps.CAPTURE, ps.CAPTURE),
                        screen_hw=hw, fps_tracker=FakeFPS())
    ts.zoom = zoom
    return ts


@pytest.fixture(params=SCREENS, ids=lambda hw: f"{hw[1]}x{hw[0]}")
def rig(request, cfg):
    return make_ts(cfg, request.param), ps.Camera(request.param)


_cache = {}


def sighting_scores(ts, cam):
    key = ("sighting", cam.screen_hw)
    if key not in _cache:
        _cache[key] = {name: ps.score(ts, cam, d, ps.est_src(ts, cam, b))
                       for name, (b, d) in ps.scenarios(cam, np.random.default_rng(0)).items()}
    return _cache[key]


def track_scores(cfg, hw):
    key = ("track", hw)
    if key not in _cache:
        cam = ps.Camera(hw, zoom=TRACK_ZOOM)
        ts = make_ts(cfg, hw, TRACK_ZOOM)
        tracks = db.make_tracks(cam, N_TRACKS, np.random.default_rng(0))
        _cache[key] = db.evaluate(ts, cam, tracks, {"src": ps.est_track})["src"]
    return _cache[key]


# --- the simulator's geometry ------------------------------------------------------

class TestSimGeometry:
    def studs(self, cam, box, d):
        """Box size back in studs at range d, via the small-angle size at the centre."""
        return (box[2] - box[0]) * d / cam.focal_px, (box[3] - box[1]) * d / cam.focal_px

    def test_standing_body_has_the_documented_size(self, rig):
        _, cam = rig
        w0, h0 = self.studs(cam, ps.project(cam, "standing", 300.0, 0.0)[0], 300.0)
        w90, _ = self.studs(cam, ps.project(cam, "standing", 300.0, math.pi / 2)[0], 300.0)
        assert w0 == pytest.approx(ps.BODY_WIDTH_HEAD_ON, rel=0.01)
        assert w90 == pytest.approx(ps.BODY_WIDTH_SIDE_ON, rel=0.01)
        assert h0 == pytest.approx(ps.BODY_HEIGHT, rel=0.01)

    def test_on_axis_box_is_centred(self, rig):
        _, cam = rig
        b = ps.project(cam, "standing", 100.0, 0.3)[0]
        assert (b[1] + b[3]) / 2 == pytest.approx(cam.screen_hw[0] / 2, abs=0.5)

    def test_size_falls_off_as_one_over_range(self, rig):
        _, cam = rig
        # far enough out that the body's own depth adds no perspective of its own
        near, far = ps.project(cam, "standing", np.array([200.0, 400.0]), 0.0)
        assert (near[3] - near[1]) / (far[3] - far[1]) == pytest.approx(2.0, rel=0.01)

    def test_off_axis_stretches_like_a_pinhole(self, rig):
        """Rectilinear projection stretches by ~1/cos^2 off-axis horizontally."""
        _, cam = rig
        c, o = ps.project(cam, "standing", 300.0, 0.0, off_deg=np.array([0.0, 15.0]), off_dir=0.0)
        stretch = (o[2] - o[0]) / (c[2] - c[0])
        assert stretch == pytest.approx(1 / math.cos(math.radians(15)) ** 2, rel=0.02)

    def test_samples_respect_cone_range_and_crop(self, rig):
        _, cam = rig
        b, d = ps.sample(cam, "standing", 500, np.random.default_rng(3))
        assert ps.inside_crop(cam, b).all()
        assert d.min() >= ps.D_RANGE[0] and d.max() <= ps.D_RANGE[1]
        h, w = cam.screen_hw
        off = np.degrees(np.arctan(np.hypot((b[:, 0] + b[:, 2]) / 2 - w / 2,
                                            (b[:, 1] + b[:, 3]) / 2 - h / 2) / cam.focal_px))
        assert off.max() <= ps.CONE_DEG + 1.0

    def test_clipped_samples_hang_off_the_crop(self, rig):
        _, cam = rig
        b, _ = ps.sample(cam, "standing", 200, np.random.default_rng(4), visible="clipped")
        assert not ps.inside_crop(cam, b).any()
        c = ps.clip_to_crop(cam, b)
        assert ((c[:, 2] - c[:, 0]) >= 4).all() and ((c[:, 3] - c[:, 1]) >= 4).all()


# --- hard properties ---------------------------------------------------------------

class TestProperties:
    def test_unoccluded_standing_target_is_hit_on_first_sight(self, rig):
        s = sighting_scores(*rig)["clean/standing"]
        assert s["head_hit"] >= 0.97
        assert abs(s["bias"]) < 0.05

    def test_occlusion_cannot_pull_the_estimate_far_in(self, rig):
        """Hiding part of a target may move the estimate either way (the model trades
        cover against pose), but never more than 15% closer than the clean sighting:
        reading in is under-drop, which misses low."""
        ts, cam = rig
        b, _ = ps.sample(cam, "standing", 1000, np.random.default_rng(1))
        clean = ps.est_src(ts, cam, b)
        for occluded in (ps.cut_bottom(b, 0.5), ps.cut_side(b, 0.3, np.random.default_rng(2))):
            assert (ps.est_src(ts, cam, occluded) >= clean * 0.85).all()

    @pytest.mark.parametrize("dist", [30.0, 300.0])
    def test_turning_in_place_never_jumps(self, rig, dist):
        """A full turn, one degree a frame on one track: the estimate (so the drop)
        moves under 2% a frame and stays within +-25% of the truth the whole way."""
        ts, cam = rig
        est = ps.est_track(ts, cam, ps.project(cam, "standing", dist, np.radians(np.arange(0, 361, 1.0))))
        assert np.abs(np.diff(est) / est[:-1]).max() < 0.02
        assert (np.abs(est / dist - 1) < 0.25).all()


# --- ratchets ----------------------------------------------------------------------

@pytest.mark.parametrize("situation", list(TRACK_FLOORS[SCREENS[0]]))
@pytest.mark.parametrize("hw", SCREENS, ids=lambda hw: f"{hw[1]}x{hw[0]}")
def test_track_head_hit_floor(cfg, hw, situation):
    got = track_scores(cfg, hw)
    floor = TRACK_FLOORS[hw][situation]
    assert got[situation] >= floor, (
        f"tracks/{situation}: head hit {got[situation]:.1%} fell below its floor {floor:.0%}")


@pytest.mark.parametrize("scenario", list(SIGHTING_FLOORS[SCREENS[0]]))
def test_sighting_head_hit_floor(rig, scenario):
    ts, cam = rig
    got = sighting_scores(ts, cam)[scenario]
    floor = SIGHTING_FLOORS[cam.screen_hw][scenario]
    assert got["head_hit"] >= floor, (
        f"{scenario}: head hit {got['head_hit']:.1%} fell below its floor {floor:.0%} "
        f"(bias {got['bias']:+.1%}, p90 |err| {got['p90_abs']:.1%})")


def test_floors_cover_every_scenario(rig):
    """A new scenario or situation needs a floor, or it isn't guarding anything."""
    ts, cam = rig
    assert set(sighting_scores(ts, cam)) == set(SIGHTING_FLOORS[cam.screen_hw])
    assert set(db.TAGS) | {"all"} == set(TRACK_FLOORS[cam.screen_hw])

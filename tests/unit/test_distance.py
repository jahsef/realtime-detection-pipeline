"""RidgeDistance: per-track state, the polynomial, and parity with how it was trained."""

import json
import math

import numpy as np
import pytest

from src.aimbot.data_parsing.distance import (MODEL_PATH, N_FEATURES, POLY_DEGREE,
                                              RidgeDistance, poly_expand, poly_index)
from tests.support import drop_bench as db
from tests.support import posesim as ps

HW = (1440, 2560)
BOX = np.array([300.0, 280.0, 340.0, 360.0])


@pytest.fixture
def rd():
    return RidgeDistance(HW, math.radians(80), (640, 640))


class TestModelFile:
    def test_shipped_weights_match_the_feature_layout(self):
        m = json.loads(MODEL_PATH.read_text())
        assert len(m["mu"]) == len(m["sd"]) == N_FEATURES
        assert len(m["w"]) == len(poly_index())
        assert m["window_frames"] == int(db.WINDOW_S * db.FPS)
        assert m["ema_alpha"] == db.EMA_ALPHA

    def test_wrong_shape_is_refused(self, tmp_path):
        m = json.loads(MODEL_PATH.read_text())
        m["w"] = m["w"][:-1]
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(m))
        with pytest.raises(ValueError):
            RidgeDistance(HW, math.radians(80), (640, 640), model_path=bad)


class TestPolynomial:
    def test_term_count(self):
        # monomials of degree <= 3 in 7 variables: C(7 + 3, 3)
        assert len(poly_index()) == math.comb(N_FEATURES + POLY_DEGREE, POLY_DEGREE)

    def test_expansion_is_the_monomials(self):
        x = np.array([[2.0, 3.0]])
        terms = sorted(poly_expand(x, poly_index(2, 2))[0])
        assert terms == sorted([1, 2, 3, 4, 6, 9])

    def test_folded_tensor_matches_the_plain_expansion(self, rd):
        """estimate() evaluates the cubic as one tensor with the standardisation folded
        in; it has to equal expanding the standardised features term by term."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(50, N_FEATURES)) * rd.sd + rd.mu
        plain = poly_expand((x - rd.mu) / rd.sd, rd.index) @ rd.w
        z = np.concatenate([x, np.ones((50, 1))], 1)
        folded = np.einsum("bi,bj,bk,ijk->b", z, z, z, rd._w2.reshape(8, 8, 8))
        np.testing.assert_allclose(folded, plain, rtol=1e-9, atol=1e-9)


class TestTrackState:
    def test_first_sighting_is_unsmoothed(self, rd):
        d = rd.estimate(1, BOX)
        assert rd.current(1) == pytest.approx(d)

    def test_tracks_do_not_share_history(self, rd):
        a = [rd.estimate(1, BOX) for _ in range(5)]
        b = rd.estimate(2, BOX)
        assert b == pytest.approx(a[0])

    def test_steady_box_settles(self, rd):
        out = [rd.estimate(1, BOX) for _ in range(200)]
        assert abs(out[-1] / out[-2] - 1) < 1e-9

    def test_smoothing_spreads_a_jump_over_frames(self, rd):
        for _ in range(100):
            rd.estimate(1, BOX)
        before = rd.current(1)
        far = BOX.copy()
        far[[0, 1]] += 10
        far[[2, 3]] -= 10                     # box halves: target ~2x as far
        after = rd.estimate(1, far)
        assert before < after < before * 1.3

    def test_track_count_is_capped(self, rd):
        for i in range(RidgeDistance.MAX_TRACKS + 10):
            rd.estimate(i, BOX)
        assert len(rd.tracks) == RidgeDistance.MAX_TRACKS
        assert 0 not in rd.tracks and RidgeDistance.MAX_TRACKS + 9 in rd.tracks

    def test_forget(self, rd):
        rd.estimate(1, BOX)
        rd.forget(1)
        assert rd.current(1) is None

    def test_accepts_a_tracker_row(self, rd):
        row = np.array([300, 280, 340, 360, 1, 0.9, 0, 0, 0, 30], dtype=np.float32)
        assert rd.estimate(1, row) == pytest.approx(rd.estimate(2, BOX), rel=1e-6)


def test_matches_the_training_pipeline():
    """Frame by frame at runtime must equal drop_bench's vectorized features + ridge +
    smoothing, the pipeline the weights were fit through. Catches the two drifting."""
    m = json.loads(MODEL_PATH.read_text())
    for hw, zoom in [((1440, 2560), 1.3), ((1080, 1920), 1.0)]:
        cam = ps.Camera(hw, zoom=zoom)
        rd = RidgeDistance(hw, math.radians(80), (640, 640))
        for k, tr in enumerate(db.make_tracks(cam, 6, np.random.default_rng(5))):
            aw, s, w = db.features(cam, tr["boxes"])
            y = poly_expand((np.concatenate([s, w], 1) - m["mu"]) / np.array(m["sd"]),
                            poly_index()) @ np.array(m["w"])
            ref = np.exp(db.ema(y - np.log(2 * np.tan(aw / 2)), m["ema_alpha"]))
            got = np.array([rd.estimate(k, b, zoom) for b in ps.to_capture(cam, tr["boxes"])])
            np.testing.assert_allclose(got, ref, rtol=1e-9)

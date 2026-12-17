"""Correctness of the targeting math. Pure CPU.

A few of these pin behavior that is surprising but deliberate (the lead EMA seeded at
BASE_LEAD_SENS, the first lead_target call counting as a target switch). If one fails
after a refactor, check whether the change was intended before "fixing" the test.
"""

import math

import numpy as np
import pytest

from src.aimbot.data_parsing.targetselector import (
    RSIDampener,
    RingBuffer2D,
    TargetSelector,
    _RSIChannel,
)
from tests.support.fakes import FakeFPS, enemy, tracked_rows


@pytest.fixture
def ts(cfg):
    return TargetSelector(cfg=cfg, detection_window_dim=(640, 640),
                          screen_hw=(1440, 2560), fps_tracker=FakeFPS(144.0))


# --- RingBuffer2D -------------------------------------------------------------

class TestRingBuffer2D:
    def test_ordered_is_most_recent_first(self):
        buf = RingBuffer2D(4)
        for i, (x, y) in enumerate([(1, 10), (2, 20), (3, 30)]):
            buf.push(x, y)
        got = buf.ordered()
        assert got.shape == (4, 2)
        np.testing.assert_array_equal(got[:3], [[3, 30], [2, 20], [1, 10]])
        np.testing.assert_array_equal(got[3], [0, 0])  # unwritten slot

    def test_wraps_and_overwrites_oldest(self):
        buf = RingBuffer2D(3)
        for i in range(5):
            buf.push(i, -i)
        np.testing.assert_array_equal(buf.ordered(), [[4, -4], [3, -3], [2, -2]])

    def test_newest(self):
        buf = RingBuffer2D(3)
        buf.push(7, 8)
        np.testing.assert_array_equal(buf.newest, [7, 8])
        buf.push(9, 10)
        np.testing.assert_array_equal(buf.newest, [9, 10])

    def test_newest_wraps_to_last_slot(self):
        buf = RingBuffer2D(2)
        buf.push(1, 1)
        buf.push(2, 2)  # idx back to 0
        np.testing.assert_array_equal(buf.newest, [2, 2])

    def test_decay_scales_everything(self):
        buf = RingBuffer2D(3)
        buf.push(10, -20)
        buf.decay(0.3)
        np.testing.assert_allclose(buf.newest, [3.0, -6.0])

    def test_push_does_not_allocate_new_buffer(self):
        buf = RingBuffer2D(4)
        before = buf.buf
        buf.push(1, 2)
        assert buf.buf is before


# --- RSI ----------------------------------------------------------------------

class TestRSI:
    def test_channel_first_update_is_none(self):
        assert _RSIChannel(4).update(5.0) is None

    def test_channel_monotonic_rise_never_produces_rsi(self):
        """avg_loss stays 0 so the channel returns None forever — by design, the
        divide would blow up. Callers treat None as 'no opinion'."""
        ch = _RSIChannel(4)
        assert all(ch.update(float(i)) is None for i in range(20))

    def test_channel_oscillation_lands_in_range(self):
        ch = _RSIChannel(4)
        vals = [v for v in (ch.update(10.0 + 5 * math.sin(i)) for i in range(40)) if v is not None]
        assert vals, "oscillating input should eventually produce RSI"
        assert all(0.0 <= v <= 100.0 for v in vals)

    def test_dampener_first_call_is_unity(self):
        assert RSIDampener().update(3.0, 4.0) == 1.0

    def test_dampener_constant_magnitude_is_unity(self):
        d = RSIDampener()
        for _ in range(50):
            assert d.update(3.0, 4.0) == 1.0

    def test_dampener_output_is_bounded(self):
        d = RSIDampener(periods=(4, 8), k=12)
        rng = np.random.default_rng(0)
        for _ in range(300):
            f = d.update(float(rng.normal(0, 5)), float(rng.normal(0, 5)))
            assert 0.33 <= f <= 1.0

    def test_dampener_uses_magnitude_not_sign(self):
        a, b = RSIDampener(), RSIDampener()
        for i in range(30):
            m = 1.0 + i % 3
            fa = a.update(m, 0.0)
            fb = b.update(0.0, -m)
        assert fa == pytest.approx(fb)


# --- distance / drop ----------------------------------------------------------

class TestDistance:
    def test_degenerate_box_returns_floor(self, ts):
        # 0 is falsy for both args -> no estimates at all -> MIN_DISTANCE, not NaN
        assert ts._calculate_distance(0, 0) == ts.MIN_DISTANCE

    def test_bigger_target_is_closer(self, ts):
        near = ts._calculate_distance(target_height_pixels=200, target_width_pixels=140)
        far = ts._calculate_distance(target_height_pixels=20, target_width_pixels=14)
        assert near < far

    def test_zoom_pushes_distance_out(self, ts):
        ts.zoom = 1.0
        d1 = ts._calculate_distance(target_height_pixels=60, target_width_pixels=42)
        ts.zoom = 2.0
        d2 = ts._calculate_distance(target_height_pixels=60, target_width_pixels=42)
        assert d2 > d1

    def test_single_axis_estimates_are_usable(self, ts):
        assert ts._calculate_distance(target_height_pixels=60, target_width_pixels=None) > 0
        assert ts._calculate_distance(target_height_pixels=None, target_width_pixels=42) > 0

    @staticmethod
    def _angulars(ts, h, w):
        eff_v = 2 * np.atan(np.tan(ts.vfov_rad / 2) / ts.zoom)
        eff_h = 2 * np.atan(np.tan(ts.hfov_rad / 2) / ts.zoom)
        return h / (ts.screen_height / eff_v), w / (ts.screen_width / eff_h)

    @classmethod
    def _project(cls, ts, real_h, real_w, d):
        """The box a target of these real dimensions makes at distance d."""
        eff_v = 2 * np.atan(np.tan(ts.vfov_rad / 2) / ts.zoom)
        eff_h = 2 * np.atan(np.tan(ts.hfov_rad / 2) / ts.zoom)
        return (2 * math.atan(real_h / (2 * d)) * (ts.screen_height / eff_v),
                2 * math.atan(real_w / (2 * d)) * (ts.screen_width / eff_h))

    @classmethod
    def _axis_distances(cls, ts, h, w):
        """The two per-axis estimates the blend actually sees. Not the same as calling
        _calculate_distance one axis at a time — that skips the pose vote."""
        av, ah = cls._angulars(ts, h, w)
        real_h, real_w = ts._pose_dims(av, ah)
        return real_h / (2 * math.tan(av / 2)), real_w / (2 * math.tan(ah / 2))

    @classmethod
    def _blend_position(cls, ts, h, w):
        """Where the blend sits between the two axis estimates. 0 = height, 1 = width."""
        d_h, d_w = cls._axis_distances(ts, h, w)
        blended = ts._calculate_distance(h, w) / ts.DISTANCE_CALIBRATION_FACTOR
        return (blended - d_h) / (d_w - d_h)

    @classmethod
    def _trust(cls, ts, h, w):
        """(height_trust, width_trust), same clamps as the implementation. This is a
        residual now — mismatch left over after the pose vote, not against standing."""
        av, ah = cls._angulars(ts, h, w)
        real_h, real_w = ts._pose_dims(av, ah)
        r = (av / ah) / (real_h / real_w)
        return (max(ts.MIN_AXIS_TRUST, min(1.0, r)) ** 2,
                max(ts.MIN_AXIS_TRUST, min(1.0, 1.0 / r)) ** 2)

    @classmethod
    def _reference_blend(cls, ts, h, w, height_trust=None, width_trust=None, slack=None):
        """The blend written out longhand, with the trusts as free parameters so they
        can be switched off independently of the box shape."""
        d_h, d_w = cls._axis_distances(ts, h, w)
        if height_trust is None:
            height_trust, width_trust = cls._trust(ts, h, w)
        wt_h, wt_w = h ** 2 * height_trust, w ** 2 * width_trust
        blended = (d_h * wt_h + d_w * wt_w) / (wt_h + wt_w)
        slack = ts.SOFT_MIN_SLACK if slack is None else slack
        blended = min(blended, min(d_h, d_w) * slack)
        return max(ts.MIN_DISTANCE, blended * ts.DISTANCE_CALIBRATION_FACTOR)

    def test_matches_the_inverse_variance_blend(self, ts):
        for h, w in [(60, 100), (143, 100), (200, 60)]:
            assert ts._calculate_distance(h, w) == pytest.approx(
                self._reference_blend(ts, h, w))

    # --- pose recovery: the reason any of this exists --------------------------

    POSE_CASES = [
        ("crouched side-on", 3.5, 3.5),
        ("crouched head-on", 3.5, 2.0),
        ("prone side-on", 1.5, 5.0),
        ("prone head-on", 1.5, 3.5),
        ("standing head-on", 5.0, 2.0),
    ]

    @pytest.mark.parametrize("name,real_h,real_w", POSE_CASES)
    def test_recovers_distance_across_poses(self, ts, name, real_h, real_w):
        """A crouched or prone target is not a shrunken standing one — its real height
        is 3.5 or 1.5 studs. Assuming 5 is what read them as far away and piled on drop.
        Screen drop is linear in distance, so these errors are drop errors 1:1."""
        for d in (40, 80, 150, 300):
            h, w = self._project(ts, real_h, real_w, d)
            got = ts._calculate_distance(h, w) / ts.DISTANCE_CALIBRATION_FACTOR
            assert got == pytest.approx(d, rel=0.12), f"{name} at {d} studs"

    def test_standing_side_on_reads_slightly_short(self, ts):
        """Standing side-on (5x3.5) and crouched at ~45 degrees (3.5x2.45) project the
        same shape, so no estimator can separate them — the priors split the difference.
        Documented bias, and it errs short, which under-drops rather than over-drops."""
        h, w = self._project(ts, 5.0, 3.5, 100)
        got = ts._calculate_distance(h, w) / ts.DISTANCE_CALIBRATION_FACTOR
        assert 0.88 * 100 < got < 100

    def test_prone_no_longer_reads_as_a_distant_standing_target(self, ts):
        """The original complaint: prone targets got far too much drop."""
        h, w = self._project(ts, 1.5, 3.5, 100)
        as_standing = ts.TARGET_REAL_HEIGHT / (2 * math.tan(self._angulars(ts, h, w)[0] / 2))
        assert as_standing > 300, "sanity: the naive reading is ~3.3x too far"
        assert ts._calculate_distance(h, w) / ts.DISTANCE_CALIBRATION_FACTOR < 115

    def test_pose_vote_is_soft_not_a_hard_switch(self, ts):
        """A hard argmax would snap between poses on a jittery box and make the drop
        jump. Walking the aspect across the crouched/prone boundary must stay smooth."""
        seen = []
        for real_w in np.linspace(3.5, 5.0, 12):
            av, ah = self._angulars(ts, *self._project(ts, 2.5, real_w, 100))
            seen.append(ts._pose_dims(av, ah)[0])
        steps = np.abs(np.diff(seen))
        assert steps.max() < 0.6, f"pose height jumped {steps.max():.2f} studs in one step"

    # --- trust residual --------------------------------------------------------

    @pytest.mark.parametrize("name,real_h,real_w", POSE_CASES)
    def test_a_box_matching_a_known_pose_keeps_full_trust(self, ts, name, real_h, real_w):
        """Trust is a residual: if the pose vote explains the shape, nothing is left
        to distrust."""
        h, w = self._project(ts, real_h, real_w, 100)
        assert max(self._trust(ts, h, w)) == pytest.approx(1.0)

    def test_a_shape_no_pose_explains_loses_trust(self, ts):
        """Flatter than prone — nothing in POSE_DIMS accounts for it, so the height
        estimate has to give way."""
        h, w = self._project(ts, 1.5, 12.0, 100)
        assert self._trust(ts, h, w)[0] < 1.0
        assert self._blend_position(ts, h, w) > 0.5

    def test_neither_axis_is_rewarded_for_being_oversized(self, ts):
        """Both trusts clamp at 1.0 — an off-pose box can only ever lose weight."""
        for h, w in [(60, 100), (143, 100), (200, 60), (30, 100)]:
            assert max(self._trust(ts, h, w)) <= 1.0

    def test_blend_never_exceeds_the_shorter_estimate(self, ts):
        """Pose and occlusion only shrink boxes, so both axis estimates are upper bounds
        and their mean is too. SOFT_MIN_SLACK caps how far past the shorter one it sits."""
        for h, w in [(60, 100), (100, 100), (143, 100), (200, 60), (30, 100)]:
            d_h, d_w = self._axis_distances(ts, h, w)
            got = ts._calculate_distance(h, w) / ts.DISTANCE_CALIBRATION_FACTOR
            assert got <= min(d_h, d_w) * ts.SOFT_MIN_SLACK + 1e-9

    def test_drop_grows_with_flight_time(self, ts):
        assert ts._calculate_bullet_drop(0.2) > ts._calculate_bullet_drop(0.1)
        assert ts._calculate_bullet_drop(0.0) == 0.0

    def test_travel_time_scales_with_distance(self, ts):
        assert ts._calculate_travel_time(2870.0) == pytest.approx(1.0)


# --- selection ----------------------------------------------------------------

class TestSelection:
    def test_l1_distances(self):
        dets = tracked_rows([enemy(0, 0, 10, 10), enemy(100, 100, 110, 110)])
        got = TargetSelector._l1_distances(dets, (5.0, 5.0))
        np.testing.assert_allclose(got, [0.0, 200.0])

    def test_closest_detection(self, ts):
        dets = tracked_rows([enemy(300, 300, 340, 380, 1), enemy(0, 0, 40, 80, 2)])
        pick, dist = ts._get_closest_detection(dets, (320, 340))
        assert pick[4] == 1
        assert dist == pytest.approx(0.0)

    def test_crosshair_from_crosshair_class_row(self, ts):
        dets = tracked_rows([
            enemy(0, 0, 40, 80, 1),
            enemy(300, 300, 340, 340, 9, cls=2),  # crosshair class
        ])
        assert ts._get_crosshair(dets) == (320, 320)

    def test_crosshair_falls_back_to_window_center(self, ts):
        dets = tracked_rows([enemy(0, 0, 40, 80, 1)])
        assert ts._get_crosshair(dets) == (320, 320)

    def test_detection_window_center_is_xy(self, cfg):
        """detection_window_dim arrives as (h, w) and the centre is consumed as an
        (x, y) point, so a non-square capture region must not come out transposed."""
        t = TargetSelector(cfg=cfg, detection_window_dim=(480, 640),
                           screen_hw=(1440, 2560), fps_tracker=FakeFPS())
        assert t.detection_window_center == (320, 240)  # (w//2, h//2)

    def test_select_enemy_returns_none_without_enemy_class(self, ts):
        dets = tracked_rows([enemy(300, 300, 340, 340, 9, cls=2)])
        assert ts._select_enemy(dets, prioritize_oldest=False) is None

    def test_select_enemy_closest_mode_ignores_lru(self, ts):
        dets = tracked_rows([enemy(0, 0, 40, 80, 1), enemy(300, 300, 340, 380, 2)])
        pick, crosshair = ts._select_enemy(dets, prioritize_oldest=False)
        assert pick[4] == 2
        assert ts.target_lru == {}  # closest mode must not touch the LRU

    def test_priority_target_seeds_lru_on_first_call(self, ts):
        dets = tracked_rows([enemy(0, 0, 40, 80, 1), enemy(300, 300, 340, 380, 2)])
        pick = ts._get_highest_priority_target(dets, (320, 340))
        assert pick[4] == 2
        assert list(ts.target_lru) == [2.0]

    def test_priority_sticks_to_known_target_within_hysteresis(self, ts):
        crosshair = (320, 340)
        known = enemy(320, 300, 360, 380, 1)  # center (340, 340) -> l1 20
        near = enemy(315, 300, 355, 380, 2)   # center (335, 340) -> l1 15
        ts._get_highest_priority_target(tracked_rows([known]), crosshair)  # seed id 1
        pick = ts._get_highest_priority_target(tracked_rows([known, near]), crosshair)
        assert pick[4] == 1, "20 < 15*1.5, so the known target keeps the lock"

    def test_priority_drops_known_target_outside_hysteresis(self, ts):
        crosshair = (320, 340)
        far = enemy(0, 0, 40, 80, 1)
        near = enemy(300, 300, 340, 380, 2)
        ts._get_highest_priority_target(tracked_rows([far]), crosshair)
        pick = ts._get_highest_priority_target(tracked_rows([far, near]), crosshair)
        assert pick[4] == 2

    def test_lru_is_capped(self, ts):
        crosshair = (320, 320)
        for tid in range(80):
            ts._get_highest_priority_target(tracked_rows([enemy(0, 0, 10, 10, tid)]), crosshair)
        assert len(ts.target_lru) <= 64


# --- deltas -------------------------------------------------------------------

class TestDeltas:
    def test_rounds_and_signs(self, ts):
        assert ts._get_deltas((110.4, 89.6), (100, 100)) == (10, -10)

    def test_zeroes_when_at_or_past_max(self, ts):
        m = ts.max_deltas
        assert ts._get_deltas((m, 0), (0, 0)) == (0, 0)
        assert ts._get_deltas((m - 1, 0), (0, 0)) == (m - 1, 0)
        assert ts._get_deltas((0, -m), (0, 0)) == (0, 0)

    def test_get_deltas_no_enemies(self, ts):
        assert ts.get_deltas(tracked_rows([enemy(0, 0, 10, 10, 1, cls=2)])) == (0, 0)

    def test_head_offset_aims_above_center(self, cfg):
        cfg["targeting_settings"]["predict_drop"] = False
        cfg["targeting_settings"]["lead_target"] = False
        box = enemy(300, 200, 340, 300, 1)  # center y = 250, h = 100
        with_head = TargetSelector(cfg=cfg, detection_window_dim=(640, 640),
                                   screen_hw=(1440, 2560), fps_tracker=FakeFPS())
        dy_head = with_head.get_deltas(tracked_rows([box]))[1]

        cfg2 = dict(cfg)
        cfg2["targeting_settings"] = dict(cfg["targeting_settings"], head_toggle=False)
        no_head = TargetSelector(cfg=cfg2, detection_window_dim=(640, 640),
                                 screen_hw=(1440, 2560), fps_tracker=FakeFPS())
        dy_plain = no_head.get_deltas(tracked_rows([box]))[1]

        assert dy_head == dy_plain - round(100 * cfg["targeting_settings"]["base_head_offset"])

    def test_drop_compensation_aims_higher_still(self, cfg):
        cfg["targeting_settings"]["lead_target"] = False
        # small box = distant target; drop scales with distance, so a near target's
        # compensation rounds away below a pixel
        box = enemy(300, 200, 316, 240, 1)
        cfg_nodrop = dict(cfg, targeting_settings=dict(cfg["targeting_settings"], predict_drop=False))
        drop = TargetSelector(cfg, (640, 640), (1440, 2560), FakeFPS()).get_deltas(tracked_rows([box]))[1]
        plain = TargetSelector(cfg_nodrop, (640, 640), (1440, 2560), FakeFPS()).get_deltas(tracked_rows([box]))[1]
        assert drop < plain, "bullet drop should raise the aim point (smaller dy)"


# --- lead ---------------------------------------------------------------------

class TestLead:
    def test_no_lead_before_fps_warmup(self, cfg):
        t = TargetSelector(cfg, (640, 640), (1440, 2560), FakeFPS(0.0))
        for _ in range(32):
            t.update_movement_buffer((5, 3))
        assert t.lead_target(0.05, (5, 3), target_id=1, track_age=64) == (0.0, 0.0)

    def test_age_warmup_drains_lead_but_not_instantly(self, ts):
        """age_factor is 0 at track_age 0, yet _lead_sens_ema is seeded at
        BASE_LEAD_SENS — so frame one still leads a little and only decays from
        there. Pinned because 'age 0 means no lead' is the intuitive-but-wrong read."""
        for _ in range(64):
            ts.update_movement_buffer((5, 3))
        first = ts.lead_target(0.05, (5, 3), target_id=1, track_age=0)
        assert first[0] > 0
        for _ in range(40):
            later = ts.lead_target(0.05, (5, 3), target_id=1, track_age=0)
        assert abs(later[0]) < abs(first[0]) * 0.1

    def test_mature_track_leads_more_than_young_one(self, ts):
        for _ in range(64):
            ts.update_movement_buffer((5, 3))
        young = ts.lead_target(0.05, (5, 3), target_id=1, track_age=1)
        ts._lead_sens_ema = ts.BASE_LEAD_SENS  # reset the EMA so age is the only variable
        old = ts.lead_target(0.05, (5, 3), target_id=1, track_age=ts.LEAD_AGE_WARMUP_FRAMES)
        assert old[0] > young[0]

    def test_lead_follows_movement_direction(self, ts):
        for _ in range(64):
            ts.update_movement_buffer((6, -4))
        for _ in range(40):  # let the EMA spin up
            lead = ts.lead_target(0.05, (6, -4), target_id=1, track_age=64)
        assert lead[0] > 0 and lead[1] < 0

    def test_target_switch_decays_buffer(self, ts):
        for _ in range(64):
            ts.update_movement_buffer((10, 10))
        # first call counts as a switch too (last_target_id starts None), so settle first
        ts.lead_target(0.05, (10, 10), target_id=1, track_age=10)
        before = ts.buffer.newest.copy()
        ts.lead_target(0.05, (10, 10), target_id=2, track_age=10)  # switch
        np.testing.assert_allclose(ts.buffer.newest, before * ts.TARGET_SWITCH_DECAY)

    def test_first_lead_call_counts_as_a_switch(self, ts):
        """PINNING: last_target_id starts None, so the very first lead_target call
        decays a buffer that was just filled by update_movement_buffer."""
        for _ in range(64):
            ts.update_movement_buffer((10, 10))
        before = ts.buffer.newest.copy()
        ts.lead_target(0.05, (10, 10), target_id=1, track_age=10)
        np.testing.assert_allclose(ts.buffer.newest, before * ts.TARGET_SWITCH_DECAY)

    def test_no_decay_when_target_unchanged(self, ts):
        for _ in range(8):
            ts.update_movement_buffer((10, 10))
        ts.lead_target(0.05, (10, 10), target_id=7, track_age=10)
        before = ts.buffer.newest.copy()
        ts.lead_target(0.05, (10, 10), target_id=7, track_age=10)
        np.testing.assert_allclose(ts.buffer.newest, before)

    def test_movement_buffer_records_raw_deltas(self, ts):
        ts.update_movement_buffer((13, -7))
        np.testing.assert_array_equal(ts.buffer.newest, [13, -7])


# --- zoom + routing state -----------------------------------------------------

class TestZoomAndRouting:
    def test_zoom_ramps_to_final_and_clamps(self, ts):
        for _ in range(ts.zoom_interpolation_frames + 10):
            ts.update_zoom_interpolation()
        assert ts.zoom == pytest.approx(ts.final_zoom)
        assert ts.zoom_progress == 1.0

    def test_zoom_is_monotonic_while_ramping(self, ts):
        prev = ts.zoom
        for _ in range(ts.zoom_interpolation_frames):
            ts.update_zoom_interpolation()
            assert ts.zoom >= prev
            prev = ts.zoom

    def test_reset_zoom(self, ts):
        for _ in range(20):
            ts.update_zoom_interpolation()
        ts.reset_zoom()
        assert ts.zoom == ts.base_zoom and ts.zoom_progress == 0.0

    def test_prev_detection_refreshes_on_enemy(self, ts):
        ts.update_prev_detection(tracked_rows([enemy(0, 0, 40, 80, 1)]))
        assert ts._prev_detection_lifetime == 0
        assert ts._prev_detection[4] == 1

    def test_prev_detection_retained_and_aged_on_empty_frame(self, ts):
        ts.update_prev_detection(tracked_rows([enemy(0, 0, 40, 80, 1)]))
        ts.update_prev_detection(tracked_rows([]))
        ts.update_prev_detection(tracked_rows([]))
        assert ts._prev_detection[4] == 1, "stale lock must survive for the hysteresis path"
        assert ts._prev_detection_lifetime == 2

    def test_prev_detection_ages_on_crosshair_only_frame(self, ts):
        ts.update_prev_detection(tracked_rows([enemy(0, 0, 40, 80, 1)]))
        ts.update_prev_detection(tracked_rows([enemy(300, 300, 340, 340, 9, cls=2)]))
        assert ts._prev_detection_lifetime == 1

    def test_prev_detection_swaps_to_new_top_priority(self, ts):
        ts.update_prev_detection(tracked_rows([enemy(0, 0, 40, 80, 1)]))
        ts.update_prev_detection(tracked_rows([enemy(310, 310, 330, 330, 2)]))
        assert ts._prev_detection[4] == 2
        assert ts._prev_detection_lifetime == 0

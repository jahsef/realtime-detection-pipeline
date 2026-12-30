"""Aim controller (data_parsing/aim_controller.py) in a small closed loop: frames every 4 ms, the
camera turns by what the controller sends, and the screen shows that turn `delay` ms later."""
import math

import numpy as np
import pytest

from src.aimbot.data_parsing.aim_controller import AimController, CameraLog
from tests.support.cfg import default_cfg

F = (0.3, 0.3)       # px per count
FRAME = 4_000_000    # ns
MS = 1_000_000


def params(**kw):
    p = dict(default_cfg()["targeting_settings"]["aim_controller"], enabled=True,
             px_per_count_hip=list(F), px_per_count_ads=list(F), auto_delay=False)
    p.update(kw)
    return p


def run(ctrl_params, target, *, delay_ms=6.0, seconds=1.0, hand=None, pulls=(), see_hand=True, ctrl=None, cam=None,
        jitter_ms=0.0):
    """target(t_s) -> (x, y) world px. hand(t_s) -> camera counts per frame from the user.
    pulls: frame indices where a 20-count recoil pull goes out (with its kick on the screen).
    jitter_ms: frame times vary by up to this (real ones do; with a perfectly regular clock,
    delays between two frame-relative send times cannot be told apart).
    Returns (ctrl, on-screen errors per frame)."""
    rng = np.random.default_rng(0)
    cam = cam or CameraLog(keep_s=5)
    hand_log = CameraLog(keep_s=5) if see_hand else None
    ctrl = ctrl or AimController(ctrl_params, cam, hand=hand_log)
    kicks = CameraLog(keep_s=5)   # camera px the game's recoil moved, unseen by the camera log
    errs = []
    D = int(delay_ms * MS)
    t0 = 10**9
    for k in range(int(seconds * 1e9 / FRAME)):
        t = t0 + k * FRAME + int(rng.uniform(-jitter_ms, jitter_ms) * MS)
        if hand is not None:
            hx, hy = hand(k * FRAME / 1e9)
            cam.add(t - 1, hx, hy)
            if hand_log is not None:
                hand_log.add(t - 1, hx, hy)
        if k in pulls:
            kicks.add(t - 1, 0.0, -20 * F[1])  # the gun kicks the view up...
            cam.add(t - 1, 0.0, 20.0)          # ...and the pull sends 20 counts down to cancel it
            ctrl.note_pull(t - 1, 0.0, 20.0)
        cx, cy = cam.until(t - D)
        tx, ty = target(k * FRAME / 1e9)
        err = (tx - F[0] * cx, ty - F[1] * cy - kicks.until(t - D)[1])
        errs.append(err)
        dx, dy = ctrl.update(t, err, 1, 1.0)
        cam.add(t + 2 * MS, dx, dy)   # sent 2 ms after the grab
    return ctrl, np.array(errs)


def steady(errs, skip=0.3):
    e = errs[int(len(errs) * skip):]
    return float(np.sqrt((e ** 2).sum(1).mean()))


class TestCameraLog:
    def test_until_and_total(self):
        log = CameraLog()
        log.add(10, 1, 2)
        log.add(20, 3, 4)
        assert log.until(5) == (0, 0)
        assert log.until(10) == (1, 2)
        assert log.until(15) == (1, 2)
        assert log.until(25) == (4, 6) == log.total()

    def test_old_events_fold_into_the_base(self):
        log = CameraLog(keep_s=1.0)
        log.add(0, 5, 0)
        log.add(int(2e9), 1, 0)
        assert log.until(int(1.5e9)) == (5, 0)  # the first event is gone but still counted
        assert log.total() == (6, 0)

    def test_buffer_wraps_and_grows(self):
        """Past capacity the live events move to the front (or the buffer doubles), and every
        lookup still matches a plain cumulative sum."""
        rng = np.random.default_rng(0)
        log = CameraLog(keep_s=0.05, capacity=8)
        ts, cs = [], []
        t = 0
        for _ in range(500):
            t += int(rng.integers(0, 3e6))
            dx = float(rng.normal())
            log.add(t, dx, 0.0)
            ts.append(t)
            cs.append((cs[-1] if cs else 0.0) + dx)
            q = np.array([t - int(rng.integers(0, 4e7)), t, t - 10**9])
            want = [cs[i] if (i := np.searchsorted(ts, x, "right") - 1) >= 0 else 0.0 for x in q]
            if q[0] < t - 5e7:   # before the kept window: the base, i.e. the last folded event
                continue
            assert np.allclose(log.until_many(q)[:2, 0], want[:2])
            assert log.until(int(q[0]))[0] == pytest.approx(want[0])


class TestTracking:
    def test_moving_target_no_lag(self):
        _, e = run(params(), lambda t: (100 * t, 30 * t))  # 100 px/s across
        assert steady(e) < 0.5

    def test_without_feedforward_or_integral_a_soft_controller_lags(self):
        tgt = lambda t: (100 * t, 0.0)
        _, e_soft = run(params(tau_s=0.04, feedforward=False, ki=0.0), tgt)
        _, e_new = run(params(), tgt)
        assert steady(e_soft) > 3 and steady(e_new) < 0.5

    def test_step_settles_without_overshoot(self):
        """In-flight subtraction: moving the whole error per frame must not count the previous
        frame's correction, which is not on screen yet, as error again."""
        _, e = run(params(tau_s=0.0, ki=0.0), lambda t: (50.0, 0.0), seconds=0.3)
        x = e[:, 0]
        assert x.min() > -5           # no swing past the target
        assert abs(x[-1]) < 0.5
        assert np.argmax(np.abs(x) < 1) * 4 < 30   # on it within 30 ms

    def test_without_in_flight_subtraction_full_gain_oscillates(self):
        """What the subtraction prevents: same loop, but the controller is told nothing is in
        flight and the screen delay is 0, while it really is 6 ms."""
        _, e = run(params(tau_s=0.0, ki=0.0, delay_ms=0.0), lambda t: (50.0, 0.0), seconds=0.3)
        assert e[:, 0].min() < -20

    def test_hand_movement_is_kept_then_fades(self):
        """Moving the mouse off the aim point (to lead, say) is not corrected straight back: it is
        an offset that fades over hand_offset_tau_s."""
        hand = lambda t: (10.0, 0.0) if 0.2 <= t < 0.224 else (0.0, 0.0)   # 60 counts right = 18 px
        _, e = run(params(), lambda t: (0.0, 0.0), hand=hand, seconds=2.5)
        k_after = int(0.26e9 / FRAME)
        assert e[k_after, 0] < -14                      # still where the hand put it
        assert abs(e[int(2.4e9 / FRAME), 0]) < 2        # eased back after ~4 tau

    def test_without_hand_information_the_hand_is_corrected(self):
        hand = lambda t: (10.0, 0.0) if 0.2 <= t < 0.224 else (0.0, 0.0)
        _, e = run(params(), lambda t: (0.0, 0.0), hand=hand, see_hand=False, seconds=0.6)
        assert abs(e[int(0.4e9 / FRAME), 0]) < 2

    def test_recoil_pull_is_not_undone(self):
        _, e = run(params(ki=0.0), lambda t: (0.0, 0.0), pulls=(50, 120, 190))
        assert np.abs(e[60:]).max() < 1.0


class TestAutoDelay:
    @pytest.mark.parametrize("true_ms", [3.0, 12.0])
    def test_learns_the_screen_delay(self, true_ms):
        tgt = lambda t: (40 * math.sin(7 * t), 25 * math.sin(5 * t + 1))
        ctrl, e = run(params(auto_delay=True, delay_ms=6.0), tgt, delay_ms=true_ms, seconds=4.0, jitter_ms=1.5)
        assert abs(ctrl.delay_ns / MS - true_ms) <= 1.5
        assert steady(e, skip=0.5) < 2.0


class TestLead:
    def test_lead_is_velocity_times_flight_time_capped(self):
        cam = CameraLog()
        c = AimController(params(lead_scale=1.0, max_lead_studs_s=24.0), cam)
        t = 10**9
        for k in range(200):  # target crossing at 300 px/s, camera still
            c.update(t + k * FRAME, (300 * k * FRAME / 1e9, 0.0), 1, 1.0)
        c.update(t + 200 * FRAME, (300 * 200 * FRAME / 1e9, 0.0), 1, 1.0, tof_s=0.1, distance=1000.0, px_per_rad=1000.0)
        assert c.last["lead"][0] == pytest.approx(24.0 / 1000.0 * 1000.0 * 0.1, rel=0.02)  # capped: 24 px/s * 0.1 s
        c.update(t + 201 * FRAME, (300 * 201 * FRAME / 1e9, 0.0), 1, 1.0, tof_s=0.1, distance=10.0, px_per_rad=1000.0)
        assert c.last["lead"][0] == pytest.approx(300 * 0.1, rel=0.05)  # under the cap: 300 px/s * 0.1 s

    def test_new_target_resets_the_filter(self):
        c = AimController(params(), CameraLog())
        t = 10**9
        for k in range(100):
            c.update(t + k * FRAME, (300 * k * FRAME / 1e9, 0.0), 1, 1.0)
        assert c.last["vel"][0] > 200
        c.update(t + 100 * FRAME, (5.0, 0.0), 2, 1.0)
        assert c.last["vel"][0] == 0.0


class TestBotWiring:
    """Aimbot with aim_controller.enabled, through the real _stage_aim (tests/support/loop_harness)."""

    @pytest.fixture
    def bot(self, monkeypatch):
        from src.aimbot import aimbot as aimbot_mod
        from tests.support.loop_harness import bare_aimbot
        monkeypatch.setattr(aimbot_mod, "start_user_mouse_reader", lambda cb: None)  # no devices
        cfg = default_cfg()
        cfg["targeting_settings"]["aim_controller"]["enabled"] = True
        cfg["targeting_settings"]["min_frames_to_target"] = 0
        cfg["input_settings"]["on_click_pull_down_px"] = 30
        b = bare_aimbot(cfg)
        b._setup_aim_controller()
        return b

    def _frame(self, bot, rows, active=True):
        from tests.support.fakes import tracked_rows
        bot._t_grab = (bot._frame_count + 1) * FRAME + 10**9
        return bot._stage_aim(tracked_rows(rows), active)

    def test_counts_go_out_in_the_targets_direction(self, bot):
        from tests.support.fakes import enemy
        raw, sent = self._frame(bot, [enemy(340, 300, 360, 360)])   # right of and above centre
        dx, dy = bot.mousemover.counts[-1]
        assert raw[0] > 0 and dx > 0
        assert bot.mousemover.moves == []   # the sensitivity curve is bypassed
        c = bot.aim_controller
        f = c.px_per_count(bot.target_selector.zoom)
        ex, ey = c.last["err"]
        g = c._gain(1 / 240, float(np.hypot(ex, ey)), 0.5 * (f[0] + f[1]))  # sensitivity_settings share
        assert 0 < g < 1
        assert dx == pytest.approx(g * raw[0] / f[0], rel=0.05)

    def test_no_target_or_inactive_resets_the_filter(self, bot):
        from tests.support.fakes import enemy
        self._frame(bot, [enemy(400, 300, 420, 360)])
        assert bot.aim_controller._kx is not None
        self._frame(bot, [enemy(400, 300, 420, 360)], active=False)
        assert bot.aim_controller._kx is None

    def test_recoil_pull_is_noted(self, bot):
        bot.inputdetector.is_lmb_pressed = True
        self._frame(bot, [])
        assert bot.mousemover.pulls == [(0.0, 30.0)]
        assert bot.aim_controller._unseen.total() == (0.0, 30.0)

    def test_legacy_momentum_buffer_is_not_fed(self, bot):
        from tests.support.fakes import enemy
        assert bot.cfg["targeting_settings"]["lead_target"]  # on, so the legacy path would push
        for _ in range(5):
            self._frame(bot, [enemy(400, 300, 420, 360)])
        assert bot.target_selector.buffer.idx == 0


def test_numpy_float32_inputs_reach_the_mouse_thread_as_plain_floats():
    """Tracker boxes are float32; the drain's math.trunc rejects np.float32 and the mouse thread
    died on the first aimed frame."""
    from src.aimbot.input.mousemover import DeltaDrain, MouseMover
    c = AimController(params(), CameraLog())
    dx, dy = c.update(10**9, (np.float32(12.5), np.float32(-3.25)), np.float32(4), np.float32(1.0))
    assert type(dx) is float and type(dy) is float
    d = DeltaDrain(drain_alpha=0.25, min_step_px=1.0)
    d.add(np.float32(7.5), np.float32(-2.5))
    assert d.tick() is not None
    m = MouseMover(1.0, 0.0, 256, 0, 0, 0)
    m.move_counts(np.float32(2.6), np.float32(-1.2))


class TestSensitivity:
    SENS = dict(overall_sens=0.25, sens_scaling=1.0, max_deltas=256)

    def test_overall_sens_is_the_share_closed_per_240fps_frame(self):
        """Old meaning: counts per px of error, so the screen share is overall_sens * px_per_count."""
        c = AimController(params(), CameraLog(), sens=self.SENS)
        assert c._gain(1 / 240, 10.0, 0.3) == pytest.approx(0.075)
        assert c._gain(1 / 120, 10.0, 0.3) == pytest.approx(1 - 0.925 ** 2)  # same feel at half the fps
        assert AimController(params(), CameraLog(), sens=dict(self.SENS, overall_sens=4.0))._gain(1 / 240, 10, 0.3) == 1.0

    def test_sens_scaling_softens_big_errors(self):
        c = AimController(params(), CameraLog(), sens=dict(self.SENS, sens_scaling=0.1))
        assert c._gain(1 / 240, 200.0, 0.3) < 0.5 * c._gain(1 / 240, 2.0, 0.3)

    def test_low_sens_snaps_slower_but_still_follows_without_lag(self):
        low = dict(self.SENS, overall_sens=0.33)  # ~10% of the error per frame at 0.3 px/count
        _, step_full = run(params(), lambda t: (50.0, 0.0), seconds=0.3)
        _, step_low = run(None, lambda t: (50.0, 0.0), seconds=0.3,
                          ctrl=AimController(params(), cam := CameraLog(keep_s=5), sens=low), cam=cam)
        t_full = np.argmax(np.abs(step_full[:, 0]) < 1)
        t_low = np.argmax(np.abs(step_low[:, 0]) < 1)
        assert t_low > 2 * t_full
        _, moving = run(None, lambda t: (100 * t, 0.0),
                        ctrl=AimController(params(), cam2 := CameraLog(keep_s=5), sens=low), cam=cam2)
        assert steady(moving) < 0.5


def test_zooming_in_does_not_read_as_target_velocity():
    """RMB zoom-in with thousands of counts already sent this session: screen px per count changes
    every frame. Filtering in px multiplied the whole count total by that change and read it as
    ~20000 px/s, flicking the aim on acquisition."""
    hip, ads = (0.2, 0.2), (0.3, 0.3)
    cam = CameraLog(keep_s=5)
    cam.add(1, 5000.0, -3000.0)          # the session so far
    c = AimController(params(px_per_count_hip=list(hip), px_per_count_ads=list(ads)), cam,
                      base_zoom=1.0, ads_zoom=1.4)
    angle = (40.0, -10.0)                # target's offset from the crosshair, in counts
    vmax = 0.0
    for k in range(80):
        zoom = 1.0 + 0.4 * min(1.0, (k / 69) ** 3)
        f = c.px_per_count(zoom)
        c.update(10**9 + k * FRAME, (angle[0] * f[0], angle[1] * f[1]), 1, zoom)
        cam.add(10**9 + k * FRAME + 2 * MS, 0.0, 0.0)
        if k > 2:
            vmax = max(vmax, abs(c.last["vel"][0]), abs(c.last["vel"][1]))
    assert vmax < 50


def test_tracker_keeps_ids_through_a_fast_camera_turn(monkeypatch):
    """A turn of more than a box width between frames broke every overlap match and restarted all
    tracks with new ids; with the camera's turn added before tracking they survive."""
    from src.aimbot import aimbot as aimbot_mod
    from tests.support.loop_harness import bare_aimbot
    monkeypatch.setattr(aimbot_mod, "start_user_mouse_reader", lambda cb: None)

    def run(compensate):
        cfg = default_cfg()
        cfg["targeting_settings"]["aim_controller"]["enabled"] = compensate
        bot = bare_aimbot(cfg)
        bot._setup_aim_controller()
        f = (0.156, 0.2)  # zoom 1: hip px per count
        ids, x_screen, turned = [], 320.0, 0.0
        for k in range(12):
            t = 10**9 + k * FRAME
            if k == 6:  # a 40 px turn left in one frame: the standing target jumps 40 px right
                if bot.camera_log is not None:
                    bot.camera_log.add(t - 10 * MS, -40 / f[0], 0.0)
                turned = 40.0
            bot._t_grab = t
            det = np.array([[x_screen + turned, 320, 12, 26, 0.9, 0]], dtype=np.float32)
            out = bot._stage_track(det, np.empty((0, 6), np.float32))
            ids.append(int(out[0, 4]) if len(out) else None)
            if len(out):
                assert out[0, 0] == pytest.approx(x_screen + turned - 6, abs=1.5)  # back in screen px
        return ids

    assert len(set(run(compensate=True)[2:])) == 1
    assert len(set(run(compensate=False)[2:])) > 1  # what it fixes


def test_stale_frame_sends_nothing(monkeypatch):
    """Same detections as the last frame although camera movement reached the screen: an old
    image. Updating on it read the turn as target motion and flicked."""
    from src.aimbot import aimbot as aimbot_mod
    from tests.support.fakes import enemy, tracked_rows
    from tests.support.loop_harness import bare_aimbot
    monkeypatch.setattr(aimbot_mod, "start_user_mouse_reader", lambda cb: None)
    cfg = default_cfg()
    cfg["targeting_settings"]["aim_controller"]["enabled"] = True
    cfg["targeting_settings"]["min_frames_to_target"] = 0
    bot = bare_aimbot(cfg)
    bot._setup_aim_controller()
    rows = tracked_rows([enemy(340, 300, 360, 360)])
    bot._t_grab = 10**9
    bot._same_dets = False
    bot._camera_shift()
    bot._stage_aim(rows, True)
    n = len(bot.mousemover.counts)
    bot.camera_log.add(10**9 + MS, 30.0, 0.0)          # counts that are on screen by the next grab
    bot._t_grab = 10**9 + FRAME + 6 * MS
    bot._same_dets = True                              # ...but the picture did not change
    bot._camera_shift()
    raw, sent = bot._stage_aim(rows, True)
    assert sent == (0, 0) and len(bot.mousemover.counts) == n
    assert bot._stale_frames == 1


def test_hand_offset_is_dropped_on_a_new_target():
    cam, hand = CameraLog(keep_s=5), CameraLog(keep_s=5)
    c = AimController(params(), cam, hand=hand)
    t = 10**9
    c.update(t, (0.0, 0.0), 1, 1.0)
    for log in (cam, hand):
        log.add(t + MS, 50.0, 0.0)
    c.update(t + FRAME, (-15.0, 0.0), 1, 1.0)
    assert c._ox == pytest.approx(50.0, rel=0.05)
    c.update(t + 2 * FRAME, (5.0, 0.0), 2, 1.0)        # flicked onto another target
    assert c._ox == 0.0


def test_hand_offset_keep_zero_corrects_the_hand_back():
    hand = lambda t: (10.0, 0.0) if 0.2 <= t < 0.224 else (0.0, 0.0)
    _, e = run(params(hand_offset_keep=0.0), lambda t: (0.0, 0.0), hand=hand, seconds=0.6)
    assert abs(e[int(0.4e9 / FRAME), 0]) < 2


def test_crosshair_offset_does_not_become_target_velocity():
    """The filter tracks the target against the screen; a crosshair that jumps (sway, a bad
    detection) only moves the final error."""
    c = AimController(params(), CameraLog())
    t = 10**9
    for k in range(60):
        xh = (0.0, 75.0) if k == 40 else (0.0, 0.0)      # one frame with the crosshair 75 px off
        aim_minus_centre = (10.0, -20.0)                  # target standing still
        err = (aim_minus_centre[0] - xh[0], aim_minus_centre[1] - xh[1])
        c.update(t + k * FRAME, err, 1, 1.0, xhair=xh)
        assert abs(c.last["vel"][1]) < 1.0


ALL_OFF = {k: False for k in ("smooth_position", "in_flight", "lookahead", "feedforward", "integral",
                              "hand_offset", "stale_hold", "tracker_cmc")}


def test_all_features_off_is_the_old_proportional_controller():
    """Every switch off: command = raw visible error (counts) x the per-frame gain."""
    sens = dict(overall_sens=0.25, sens_scaling=0.0, max_deltas=256)
    c = AimController(params(features=ALL_OFF), CameraLog(), sens=sens)
    t = 10**9
    c.update(t, (0.0, 0.0), 1, 1.0)
    dx, dy = c.update(t + FRAME, (40.0, -20.0), 1, 1.0)
    g = c._gain(FRAME / 1e9, math.hypot(40, 20), 0.5 * (F[0] + F[1]))
    assert dx == pytest.approx(g * 40 / F[0]) and dy == pytest.approx(g * -20 / F[1])


def test_feature_switches_come_from_the_features_block():
    c = AimController(params(features=dict(ALL_OFF, lookahead=True)), CameraLog())
    assert c.features["lookahead"] and not c.features["feedforward"]
    assert AimController(params(), CameraLog()).features["in_flight"]


def test_feedforward_strength_scales_the_lag_on_a_mover():
    """At a low sensitivity the proportional part alone trails a mover by a lot; feedforward
    removes that, and a strength between 0 and 1 removes part of it."""
    sens = dict(overall_sens=0.25, sens_scaling=1.0, max_deltas=256)   # flat curve
    lag = {}
    for ff in (0.0, 0.5, 1.0):
        cam = CameraLog(keep_s=5)
        ctrl = AimController(params(features=dict(ALL_OFF, smooth_position=True, feedforward=ff)), cam, sens=sens)
        _, e = run(None, lambda t: (300.0 * t, 0.0), seconds=1.5, ctrl=ctrl, cam=cam)
        lag[ff] = e[-60:, 0].mean()
    assert lag[0.0] > 10 and abs(lag[1.0]) < 3 and 0.3 * lag[0.0] < lag[0.5] < 0.7 * lag[0.0]


def test_aim_ahead_velocity_capped():
    """A target faster than max_ahead_px_s is aimed ahead as if it moved at the cap."""
    def ahead(cap):
        c = AimController(params(delay_ms=10.0, lookahead_extra_ms=0.0, max_ahead_px_s=cap, features=dict(
            feedforward=0.0, integral=False, hand_offset=False, in_flight=False, smooth_position=False)),
            CameraLog())
        t = 0
        for i in range(200):          # 3000 px/s to the right, nothing sent: the camera stays put
            t += int(1e9 / 240)
            c.update(t, (3000.0 * i / 240, 0.0), 1, 1.0)
        return c.last["aim"][0] - c.last["world"][0]
    assert abs(ahead(1200.0) - 12.0) < 1.0   # 1200 px/s * 10 ms
    assert ahead(0.0) > 25.0                 # uncapped: ~3000 px/s * 10 ms

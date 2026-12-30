"""Model-based aim controller: knows where the camera is, filters where the target is, and
moves the camera onto it without waiting for the screen to catch up.

Coordinates. "World" here is screen px with the camera's own motion taken out:
    world = (target on screen - crosshair) + px_per_count * (camera counts visible on that frame)
so a target standing still has a constant world position however the camera turns. Camera counts
are every count that moved the view: the bot's aim, and the physical mouse when it can be read
(CameraLog). They become visible on screen `delay_ms` after they are sent (measured ~6 ms from
recordings, scripts/fit_recording.py).

Per frame:
  1. world measurement from the box and the camera counts visible at grab time
  2. constant-velocity Kalman per axis (reset on a new target or a zoom change)
  3. predict the target ahead by the screen delay + `lookahead_extra_ms`, when this frame's
     movement lands (velocity capped at max_ahead_px_s, also for the lead in 7)
  4. error = predicted world - every count already committed (sent, in flight or still queued).
     Subtracting what is in flight is what lets the gain be high without overshoot: the next frame
     no longer sees the previous correction as error still to fix
  5. command = g * error + (1 - g) * v * frame_dt. g is the share of the error closed this frame,
     from sensitivity_settings with their old meaning (see _gain), normalised to 240 fps; without
     sensitivity settings (the simulator), g = 1 - exp(-frame_dt / tau_s). The velocity term
     removes the lag a proportional controller always has on a moving target
  5b. the user's hand: physical mouse movement on the current target is added to the aim point as an
     offset that fades with hand_offset_tau_s. So moving off the target (to lead it, or to pick a
     different spot) is kept rather than corrected straight back, and the controller eases back
     to its own aim point only once the hand stops. The hand's counts are still camera motion, so
     they never read as target motion
  6. optional integral of the visible error (slow biases: game recoil kick, wrong px_per_count)
  7. optional bullet lead: velocity * time of flight, with the velocity capped at
     max_lead_studs_s / distance (angular speed of a target running at that speed)

The output is mouse counts, already in the game's units, so it bypasses the sensitivity curve.
Recoil pulls (MouseMover.pull) compensate a kick the camera log cannot see, so they are logged
as negative "unseen" counts (note_pull) and cancel out of the model instead of being undone.
"""
import math
import threading

import numpy as np


class CameraLog:
    """Timestamped camera counts from every source, as cumulative sums, thread-safe.

    add() is called from the mouse thread (bot emits) and the evdev thread (physical mouse);
    the controller reads cumulative counts up to a time. Only the last `keep_s` are kept; the
    running totals before them are folded into a base. Kept in numpy buffers: events live in
    [i0, n), and row i0 - 1 always holds the base, so a lookup is c[i0 - 1 + searchsorted] and
    the delay tracker's 19 lookups are one call."""

    def __init__(self, keep_s: float = 2.0, capacity: int = 4096):
        self._keep_ns = int(keep_s * 1e9)
        self._lock = threading.Lock()
        self._t = np.empty(capacity, np.int64)
        self._c = np.empty((capacity, 2))  # cumulative after each event
        self._t[0], self._c[0] = np.iinfo(np.int64).min, (0.0, 0.0)  # the base row
        self._i0 = self._n = 1
        self._tot = (0.0, 0.0)

    def add(self, t_ns: int, dx: float, dy: float) -> None:
        with self._lock:
            tx, ty = self._tot[0] + dx, self._tot[1] + dy
            self._tot = (tx, ty)
            n = self._n
            # events can arrive slightly out of order across threads; keep the buffer sorted
            if n > self._i0 and t_ns < self._t[n - 1]:
                t_ns = int(self._t[n - 1])
            if n == len(self._t):  # full: move base row + live events to the front, doubling if over half
                keep = n - self._i0 + 1
                cap = len(self._t) * (2 if keep > len(self._t) // 2 else 1)
                t2, c2 = (np.empty(cap, np.int64), np.empty((cap, 2))) if cap > len(self._t) else (self._t, self._c)
                t2[:keep], c2[:keep] = self._t[self._i0 - 1:n], self._c[self._i0 - 1:n]
                self._t, self._c, self._i0, n = t2, c2, 1, keep
            self._t[n] = t_ns
            self._c[n] = tx, ty
            self._n = n = n + 1
            limit = t_ns - self._keep_ns
            if self._t[self._i0] < limit:  # older events fold into the base (the last of them)
                self._i0 += int(np.searchsorted(self._t[self._i0:n], limit, "left"))

    def total(self) -> tuple[float, float]:
        with self._lock:
            return self._tot

    def until(self, t_ns: int) -> tuple[float, float]:
        """Cumulative counts of every event at or before t_ns."""
        with self._lock:
            i0, n = self._i0, self._n
            if t_ns >= self._t[n - 1]:
                return self._tot
            j = i0 - 1 + int(np.searchsorted(self._t[i0:n], t_ns, "right"))
            return float(self._c[j, 0]), float(self._c[j, 1])

    def until_many(self, t_ns: np.ndarray) -> np.ndarray:
        """until() for every time in t_ns, as a (len(t_ns), 2) array."""
        with self._lock:
            i0, n = self._i0, self._n
            return self._c[i0 - 1 + np.searchsorted(self._t[i0:n], t_ns, "right")]

    @property
    def empty(self) -> bool:
        return self._n == self._i0


class _AxisKalman:
    """Constant-velocity Kalman filter on one axis, white-acceleration process noise."""

    __slots__ = ("p", "v", "P00", "P01", "P11")

    def __init__(self, p: float, var_p: float, var_v: float):
        self.p, self.v = p, 0.0
        self.P00, self.P01, self.P11 = var_p, 0.0, var_v

    def predict(self, dt: float, q: float) -> None:
        self.p += self.v * dt
        P00, P01, P11 = self.P00, self.P01, self.P11
        dt2 = dt * dt
        self.P00 = P00 + 2 * dt * P01 + dt2 * P11 + q * dt2 * dt / 3
        self.P01 = P01 + dt * P11 + q * dt2 / 2
        self.P11 = P11 + q * dt

    def update(self, z: float, r: float) -> float:
        s = self.P00 + r
        k0, k1 = self.P00 / s, self.P01 / s
        y = z - self.p
        self.p += k0 * y
        self.v += k1 * y
        P00, P01, P11 = self.P00, self.P01, self.P11
        self.P00 = (1 - k0) * P00
        self.P01 = (1 - k0) * P01
        self.P11 = P11 - k1 * P01
        return y


# Tuning, from scripts/sim_aim.py on recorded sessions (docs/aim_controller.md). Constants, not config:
# the sim and tests pass overrides through the cfg dict, the bot only sets enabled and px_per_count.
DEFAULTS = dict(
    delay_ms=6.0,            # starting guess for the screen delay; auto_delay measures it live
    auto_delay=True,
    lookahead_extra_ms=2.0,  # aim ahead of the frame by the delay plus this
    max_ahead_px_s=1200.0,   # velocity cap for lookahead and lead (not feedforward), screen px/s;
                             # close targets give velocity spikes that threw the aim far ahead
    tau_s=0.0,               # settle time when no sensitivity settings are given (sim, tests)
    accel_px_s2=3000.0,      # Kalman process noise: target acceleration it allows
    meas_px=2.0,             # Kalman measurement noise: box jitter
    feedforward=True,
    ki=5.0,                  # integral gain on the visible error, 1/s
    i_max_px=30.0,
    i_zone_px=8.0,           # only integrate this close to the target (no windup on acquisition)
    hand_offset_tau_s=0.5,   # how long a hand movement off the aim point is kept (fades with this)
    hand_offset_keep=1.0,    # share of a hand movement kept as offset: 1 all, 0 corrected straight back
    max_lead_studs_s=24.0,   # lead velocity cap: a target running at this speed
    lead_scale=1.0,
    max_step_counts=512,
    vel_gate=0.0,
    # feature switches (config: aim_controller.features). All off but none = the old controller:
    # the raw screen error times the sensitivity curve, per 240 fps frame
    smooth_position=True,    # aim at the filtered target position, not the raw box of this frame
    in_flight=True,          # error against everything committed (sent, in flight, queued) instead
                             # of against what this frame shows; lets high sensitivity not overshoot
    lookahead=True,          # aim ahead by the screen delay + lookahead_extra_ms
    integral=True,           # integral term (ki)
    hand_offset=True,        # the user's mouse movement is kept as an offset (5b)
    stale_hold=True,         # read by Aimbot: hold on repeated frames
    tracker_cmc=True,        # read by Aimbot: camera-motion compensation for the tracker
)
FEATURES = ("smooth_position", "in_flight", "lookahead", "feedforward", "integral", "hand_offset",
            "stale_hold", "tracker_cmc")


class AimController:
    """See the module docstring. From targeting_settings.aim_controller:

    px_per_count_hip, px_per_count_ads: (x, y) screen px per mouse count at zoom 1 and at full ADS
        zoom; interpolated linearly in zoom between them (scripts/fit_recording.py)

    The rest are DEFAULTS above, overridable through the same dict (the simulator does):
    delay_ms: counts sent at t are on screen from t + delay_ms. The loop is only stable within about
        +-4 ms of the true value, which can change with game fps, vsync or window mode, so with
        auto_delay it is measured live instead: delay_ms is the starting guess
    lookahead_extra_ms: aim ahead of grab time by the delay plus this (processing and drain time)
    max_ahead_px_s: speed cap, screen px/s, on the velocity used by the lookahead and the lead
    tau_s: settle time of the remaining error; 0 = move the whole error each frame
    accel_px_s2: Kalman process noise, typical target acceleration in px/s^2 (higher = follows
        reversals faster, noisier velocity)
    meas_px: measurement noise of the aim point, px
    feedforward: add the velocity term
    ki: integral gain on the visible error, 1/s (0 = off); i_max_px clamps it; it only integrates
        while the visible error is under i_zone_px, so a big acquisition jump does not wind it up
    max_lead_studs_s: lead velocity cap, studs/s; lead_scale multiplies the lead
    """

    def __init__(self, cfg: dict, camera: CameraLog, base_zoom: float = 1.0, ads_zoom: float = 1.0,
                 hand: CameraLog | None = None, sens: dict | None = None):
        """camera: every count that moves the view (bot and hand). hand: just the physical mouse,
        also present in camera, for the hand offset (5b); None if it cannot be read.
        sens: sensitivity_settings (overall_sens, sens_scaling, max_deltas); None uses tau_s."""
        cfg = dict(DEFAULTS, **cfg)
        cfg.update(cfg.pop("features", None) or {})   # config nests the switches under "features"
        self.features = {k: bool(cfg[k]) for k in FEATURES}
        # feedforward may be a strength: true = 1, false = 0, or anything between
        self.ff_scale = float(cfg["feedforward"])
        self.sens = sens
        self.camera = camera
        self.hand = hand
        self.hand_tau = cfg["hand_offset_tau_s"]
        self.hand_keep = cfg["hand_offset_keep"]
        self.hip = tuple(cfg["px_per_count_hip"])
        self.ads = tuple(cfg["px_per_count_ads"])
        self.base_zoom, self.ads_zoom = base_zoom, ads_zoom
        self.delay_ns = int(cfg["delay_ms"] * 1e6)
        self.auto_delay = cfg["auto_delay"]
        self._delays_ns = np.arange(2, 21, dtype=np.int64) * 1_000_000
        self._dscore = np.zeros(len(self._delays_ns))
        self._dn = 0
        self._w1 = self._d1 = None  # per candidate: last world measurement, last first difference
        self._i_cur = (None, 0)     # (delay_ns, its candidate index), cached
        self.lookahead_extra_ns = int(cfg["lookahead_extra_ms"] * 1e6)
        self.max_ahead_px_s = float(cfg["max_ahead_px_s"])
        self.tau = cfg["tau_s"]
        self.q = cfg["accel_px_s2"] ** 2
        self.r = cfg["meas_px"] ** 2
        self.feedforward = cfg["feedforward"]
        self.ki = cfg["ki"]
        self.i_max = cfg["i_max_px"]
        self.i_zone = cfg["i_zone_px"]
        self.max_lead_studs_s = cfg["max_lead_studs_s"]
        self.lead_scale = cfg["lead_scale"]
        self.max_step_counts = cfg["max_step_counts"]
        self.vel_gate = cfg["vel_gate"]
        # recoil pulls are unseen-kick compensation: tracked so they cancel out of the model
        self._unseen = CameraLog()
        self.reset()

    def reset(self) -> None:
        self._ox = self._oy = 0.0   # hand offset, counts
        self._hand_prev = None
        self._w1 = self._d1 = None
        self._kx = self._ky = None
        self._target = None
        self._f = None
        self._t_last = None
        self._ix = self._iy = 0.0
        self.last = None  # diagnostics of the last update

    def note_pull(self, t_ns: int, dx: float, dy: float) -> None:
        """A recoil pull was queued: its counts will appear in the camera log, but they only
        cancel the game's kick, so the model must not count them as camera motion."""
        self._unseen.add(t_ns, dx, dy)

    def px_per_count(self, zoom: float) -> tuple[float, float]:
        span = self.ads_zoom - self.base_zoom
        a = 0.0 if span <= 1e-9 else min(1.0, max(0.0, (zoom - self.base_zoom) / span))
        return (self.hip[0] + a * (self.ads[0] - self.hip[0]),
                self.hip[1] + a * (self.ads[1] - self.hip[1]))

    def _cam(self, t_ns=None) -> tuple[float, float]:
        """Camera counts that moved the view (all sources minus pulls), up to t_ns or all."""
        if t_ns is None:
            cx, cy = self.camera.total()
            ux, uy = self._unseen.total()
        else:
            cx, cy = self.camera.until(t_ns)
            ux, uy = self._unseen.until(t_ns)
        return cx - ux, cy - uy

    def _cam_many(self, t_ns: np.ndarray) -> np.ndarray:
        """_cam(t) for every time in t_ns, (len(t_ns), 2)."""
        cams = self.camera.until_many(t_ns)
        if self._unseen.empty:
            ux, uy = self._unseen.total()
            if ux or uy:
                cams -= (ux, uy)
            return cams
        return cams - self._unseen.until_many(t_ns)

    def update(self, t_grab_ns: int, err_xy, target_id, zoom: float,
               tof_s: float = 0.0, distance: float | None = None, px_per_rad: float | None = None,
               xhair=(0.0, 0.0)):
        """err_xy: aim point minus crosshair on this frame, px; None if no target.
        xhair: crosshair minus window centre, px. The filter tracks the target against the screen
        (err + xhair), and the crosshair offset only enters the final error, so a moving or
        misdetected crosshair never reads as target velocity.
        Returns the (dx, dy) mouse counts to queue now.

        The filter works in mouse counts, not screen px: a count is a fixed camera angle, so a
        target's position in counts does not change while the zoom does (screen px per count
        grows with zoom, and the screen error grows with it). Working in px, the zoom-in after
        RMB scaled the session's whole count total by a changing factor every frame and read as
        tens of thousands of px/s of target velocity: hard flicks on acquisition."""
        if err_xy is None:
            self.reset()
            return 0.0, 0.0
        err_xy = (float(err_xy[0]), float(err_xy[1]))  # tracker rows are numpy float32
        ox_px, oy_px = float(xhair[0]), float(xhair[1])
        fx, fy = self.px_per_count(float(zoom))
        if target_id != self._target or self._f is None:
            self._kx = self._ky = None
            self._w1 = self._d1 = None
            self._ix = self._iy = 0.0
            # a hand move that brought a new target in was acquisition, not an offset on it
            self._ox = self._oy = 0.0
            self._hand_prev = None
        self._target, self._f = target_id, (fx, fy)

        scr = (err_xy[0] + ox_px, err_xy[1] + oy_px)         # target against the screen centre, px
        if self.auto_delay:
            self._track_delay(t_grab_ns, scr, fx, fy)
        vx_c, vy_c = self._cam(t_grab_ns - self.delay_ns)   # counts visible on this frame
        wx = scr[0] / fx + vx_c                             # target, in counts
        wy = scr[1] / fy + vy_c
        rx, ry = self.r / (fx * fx), self.r / (fy * fy)
        qx, qy = self.q / (fx * fx), self.q / (fy * fy)

        if self._kx is None:
            self._kx = _AxisKalman(wx, rx, (400.0 / fx) ** 2)
            self._ky = _AxisKalman(wy, ry, (400.0 / fy) ** 2)
            dt = 1.0 / 240.0
        else:
            dt = max(1e-4, (t_grab_ns - self._t_last) / 1e9)
            self._kx.predict(dt, qx)
            self._ky.predict(dt, qy)
            self._kx.update(wx, rx)
            self._ky.update(wy, ry)
        self._t_last = t_grab_ns

        vx, vy = self._kx.v, self._ky.v          # counts/s
        if self.vel_gate:
            # trust the velocity in proportion to how far it stands above its own uncertainty:
            # box jitter makes small spurious velocities that the lookahead and feedforward turn
            # into micro flicks while already on target
            vx *= vx * vx / (vx * vx + self.vel_gate ** 2 * self._kx.P11 + 1e-12)
            vy *= vy * vy / (vy * vy + self.vel_gate ** 2 * self._ky.P11 + 1e-12)
        ft = self.features
        L = (self.delay_ns + self.lookahead_extra_ns) / 1e9 if ft["lookahead"] else 0.0
        px_, py_ = (self._kx.p, self._ky.p) if ft["smooth_position"] else (wx, wy)
        avx, avy = vx, vy                         # velocity for aiming ahead, capped
        if self.max_ahead_px_s:
            sp = math.hypot(vx * fx, vy * fy)
            if sp > self.max_ahead_px_s:
                avx, avy = vx * self.max_ahead_px_s / sp, vy * self.max_ahead_px_s / sp
        aim_x = px_ + avx * L
        aim_y = py_ + avy * L

        lead_x = lead_y = 0.0                     # px, for diagnostics
        if tof_s > 0 and self.lead_scale:
            lvx, lvy = avx * fx, avy * fy         # px/s
            if self.max_lead_studs_s and distance and px_per_rad:
                cap = self.max_lead_studs_s / max(distance, 1e-3) * px_per_rad
                sp = math.hypot(lvx, lvy)
                if sp > cap:
                    lvx, lvy = lvx * cap / sp, lvy * cap / sp
            lead_x, lead_y = lvx * tof_s * self.lead_scale, lvy * tof_s * self.lead_scale
            aim_x += lead_x / fx
            aim_y += lead_y / fy

        ki = self.ki if ft["integral"] else 0.0
        if ki and math.hypot(err_xy[0], err_xy[1]) < self.i_zone:
            # visible error while on target, i.e. what the filter cannot explain (px)
            self._ix = max(-self.i_max, min(self.i_max, self._ix + ki * err_xy[0] * dt))
            self._iy = max(-self.i_max, min(self.i_max, self._iy + ki * err_xy[1] * dt))
        if ki:
            aim_x += self._ix / fx
            aim_y += self._iy / fy

        if self.hand is not None and ft["hand_offset"]:
            # the hand's movement since the last frame joins the offset, which fades meanwhile;
            # every hand count is in the committed total below, so the two cancel and the
            # controller leaves the hand's move alone
            hx, hy = self.hand.total()
            if self._hand_prev is not None:
                decay = math.exp(-dt / self.hand_tau) if self.hand_tau > 0 else 0.0
                self._ox = self._ox * decay + self.hand_keep * (hx - self._hand_prev[0])
                self._oy = self._oy * decay + self.hand_keep * (hy - self._hand_prev[1])
            self._hand_prev = (hx, hy)
            aim_x += self._ox
            aim_y += self._oy

        if ft["in_flight"]:
            cx, cy = self._cam()   # everything committed: visible, in flight
            qcx, qcy = self._pending_counts()
            cx, cy = cx + qcx, cy + qcy
        else:
            cx, cy = vx_c, vy_c    # only what this frame shows, like the old controller
        ex = aim_x - ox_px / fx - cx              # counts; the crosshair's offset enters only here
        ey = aim_y - oy_px / fy - cy

        g = self._gain(dt, math.hypot(ex * fx, ey * fy), 0.5 * (fx + fy))
        dx_c, dy_c = g * ex, g * ey
        if self.ff_scale:
            dx_c += self.ff_scale * (1 - g) * vx * dt
            dy_c += self.ff_scale * (1 - g) * vy * dt
        n = math.hypot(dx_c, dy_c)
        if n > self.max_step_counts:
            dx_c, dy_c = dx_c * self.max_step_counts / n, dy_c * self.max_step_counts / n
        # diagnostics in screen px (and px/s) at the current zoom
        self.last = dict(world=(wx * fx, wy * fy), vel=(vx * fx, vy * fy), hand=(self._ox * fx, self._oy * fy),
                         aim=(aim_x * fx, aim_y * fy), err=(ex * fx, ey * fy),
                         lead=(lead_x, lead_y), i=(self._ix, self._iy))
        return dx_c, dy_c

    def _gain(self, dt: float, err_px: float, px_per_count: float) -> float:
        """Share of the remaining error to close this frame.

        overall_sens keeps its old meaning: counts sent per px of error (MouseMover._scale_delta),
        so per frame it closes overall_sens * px_per_count of the error (0.25 * 0.29 ~ 7% at ADS),
        here per 240 fps frame so the feel does not change with fps. sens_scaling shrinks it for
        big errors with the old curve."""
        if self.sens is None:
            return 1.0 if self.tau <= 0 else 1.0 - math.exp(-dt / self.tau)
        s = self.sens
        blend = 1.0 - math.exp(-8.0 * err_px / s["max_deltas"])
        per_frame = s["overall_sens"] * px_per_count * (1.0 + (s["sens_scaling"] - 1.0) * blend)
        per_frame = min(1.0, max(0.0, per_frame))
        if per_frame >= 1.0:
            return 1.0
        return 1.0 - (1.0 - per_frame) ** (dt * 240.0)  # per 240 fps frame -> this frame's dt

    def _track_delay(self, t_grab_ns, err_xy, fx, fy) -> None:
        """Live delay estimate. For each candidate delay, the target's world path is rebuilt with
        that delay; the right one cancels the camera's motion, a wrong one leaves a bump at every
        camera move. Scores are an EMA of squared second differences of that path (target
        acceleration adds the same to every candidate); the lowest wins, with some hysteresis.
        Only learns on frames where the camera turned, since otherwise every candidate agrees."""
        # in counts, like the filter, so zooming leaves no bump
        cams = self._cam_many(t_grab_ns - self._delays_ns)
        cams += (err_xy[0] / fx, err_xy[1] / fy)   # world measurement per candidate
        ws, w1, d1 = cams, self._w1, self._d1
        d = ws - w1 if w1 is not None else None
        if d1 is not None:
            # turn in the window = difference of the cam terms of the first and last candidate
            tx, ty = (ws[0] - ws[-1]).tolist()
            if abs(tx) * fx + abs(ty) * fy > 1.0:   # > 1 px of turn
                acc = d - d1
                sc = self._dscore
                sc *= 0.98
                sc += 0.02 * np.einsum("ij,ij->i", acc, acc)
                self._dn += 1
                if self._dn >= 50:
                    i_best = int(sc.argmin())
                    if self._i_cur[0] != self.delay_ns:
                        self._i_cur = (self.delay_ns, int(np.abs(self._delays_ns - self.delay_ns).argmin()))
                    if sc[i_best] < 0.9 * sc[self._i_cur[1]]:
                        self.delay_ns = int(self._delays_ns[i_best])
        self._w1, self._d1 = ws, d

    # queued but not yet emitted: the owner sets this to the mouse drain's pending amount
    pending_counts = None

    def _pending_counts(self) -> tuple[float, float]:
        return self.pending_counts() if self.pending_counts is not None else (0.0, 0.0)

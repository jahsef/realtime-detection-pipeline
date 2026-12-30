"""DEMO: gun-agnostic recoil mitigation from camera flow. Moves the mouse.

Camera turn per frame comes from the image (TileFlow, scripts/demo_camera_flow.py). The turn that
mouse counts explain (your hand and this script's own pulls, both read with their timestamps) is
subtracted; what is left is the turn nobody made: recoil. While LMB is held, each shot shows up as
an upward spike in that residual, repeating at the gun's fire interval. Once more than 2 spikes
arrive at a regular interval (any gun, any RPM), mitigation engages: it pulls against the
residual's net drift over the last whole fire periods (the kick-and-settle part of each shot
averages out over a period; the climb that is left is what has to be cancelled), scaled by
--sens. It drops out when LMB is released or no spike comes for 3 periods.

The residual stays the raw recoil while mitigating, since the script's own pulls are subtracted
like the hand's; so the estimate does not chase itself.

Window (always on top): residual vertical turn (px per window, up = recoil) with the spike
threshold, spikes as dots, the engaged span shaded; text: state, RPM, net climb, sine fit at that
period (share of the residual's variance a sinusoid at the fire rate explains), pull.

    python scripts/demo_recoil.py [--sens 1.0] [--size 640 640] [--grid 16 16] [--down 2]

--sens 0 shows everything without moving the mouse. q / Esc quits. Run it instead of the bot.
"""
# DEMO: not a maintained tool; would move into the bot if it proves useful.

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import cupy as cp
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aimbot import bootstrap  # noqa: E402
from src.aimbot.data_parsing.aim_controller import CameraLog  # noqa: E402
from src.aimbot.input.inputdetector import InputDetector  # noqa: E402
from src.aimbot.input.user_mouse import start_user_mouse_reader  # noqa: E402
from scripts._topmost import keep_above  # noqa: E402
from src.aimbot.utils.camera_flow import TileFlow  # noqa: E402

WINDOW = "recoil from camera flow"


class RecoilDetector:
    """Spikes in the residual vertical turn while firing, their regularity, and the net drift.

    Fed per frame with (t_s, residual turn (x, y) px, firing). A spike is the residual summed over
    the last `win_s` going above `spike_px` upward (y negative), peak taken, then re-armed once it
    falls back under half. Engages at >= min_spikes spikes whose intervals vary by under
    `max_cv`, at least `min_interval_s` apart (2000 RPM)."""

    def __init__(self, spike_px=2.0, win_s=0.015, min_spikes=3, max_cv=0.3, min_interval_s=0.03,
                 periods=8, min_fit=0.0):
        self.spike_px, self.win_s, self.min_spikes = spike_px, win_s, min_spikes
        self.max_cv, self.min_interval_s, self.periods, self.min_fit = max_cv, min_interval_s, periods, min_fit
        self.hist = deque()          # (t, rx, ry) since firing started
        self.noise = 0.0             # residual y std per frame while not firing (EMA of squares)
        self._nvar = None
        self._frame_s = 1 / 240
        self._t_prev = None
        self.reset()

    def reset(self):
        self.hist.clear()
        self.spikes = []             # spike times this burst
        self._armed, self._peak = True, None
        self.engaged = False
        self.period = None
        self.rate = (0.0, 0.0)       # net residual drift, px/s
        self.fit = 0.0

    def window_sum(self, t):
        return sum(r[2] for r in self.hist if r[0] > t - self.win_s)

    def threshold(self):
        """spike_px, raised to 5 sigma of the not-firing residual summed over the window."""
        n = max(1.0, self.win_s / self._frame_s)
        return max(self.spike_px, 5.0 * self.noise * math.sqrt(n))

    def update(self, t, resid, firing):
        if self._t_prev is not None and t > self._t_prev:
            self._frame_s += 0.05 * (t - self._t_prev - self._frame_s)
        self._t_prev = t
        if not firing:
            v = float(resid[1]) ** 2
            self._nvar = v if self._nvar is None else self._nvar + 0.01 * (v - self._nvar)
            self.noise = math.sqrt(self._nvar)
            if self.hist or self.engaged:
                self.reset()
            return
        self.hist.append((t, float(resid[0]), float(resid[1])))
        w = -self.window_sum(t)                       # upward, px
        thr = self.threshold()
        if self._armed:
            if w >= thr:
                if self._peak is None or w > self._peak[1]:
                    self._peak = (t, w)
            elif self._peak is not None:              # past the peak
                gap = self._peak[0] - self.spikes[-1] if self.spikes else None
                # a spike much sooner than the established fire interval is noise, not a shot
                early = self.period is not None and len(self.spikes) >= self.min_spikes and gap < 0.6 * self.period
                if gap is None or (gap >= self.min_interval_s and not early):
                    self.spikes.append(self._peak[0])
                self._peak = None
                self._armed = False
        elif w < thr / 2:
            self._armed = True

        iv = np.diff(self.spikes[-(self.periods + 1):])
        regular = len(iv) >= self.min_spikes - 1 and iv.std() / iv.mean() < self.max_cv
        self.period = float(iv.mean()) if len(iv) else None
        if self.engaged and self.period and t - self.spikes[-1] > 3 * self.period:
            self.engaged = False                      # stopped firing / gun empty
        if regular:
            t0 = self.spikes[-min(len(self.spikes), self.periods + 1)]
            seg = np.array([h for h in self.hist if t0 <= h[0] <= self.spikes[-1]])
            span = self.spikes[-1] - t0
            if len(seg) > 2 and span > 0:
                # slope of the accumulated residual: a line through whole periods is not pulled
                # by the shape of each kick, unlike endpoint differences
                tt = seg[:, 0] - seg[0, 0]
                self.rate = (float(np.polyfit(tt, np.cumsum(seg[:, 1]), 1)[0]),
                             float(np.polyfit(tt, np.cumsum(seg[:, 2]), 1)[0]))
                self.fit = sine_fit(seg[:, 0], seg[:, 2], self.period)
            self.engaged = self.fit >= self.min_fit
        # keep only what the drift window can use
        keep_from = t - (self.periods + 2) * (self.period or 0.2)
        while self.hist and self.hist[0][0] < keep_from:
            self.hist.popleft()


def sine_fit(t, y, period):
    """Share of y's variance a sinusoid (plus offset) at this period explains, 0..1."""
    if period is None or len(y) < 4:
        return 0.0
    a = 2 * math.pi * (t - t[0]) / period
    X = np.stack([np.ones_like(a), np.sin(a), np.cos(a)], 1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    var = float(np.var(y))
    return 0.0 if var <= 1e-12 else max(0.0, 1.0 - float(np.var(y - X @ coef)) / var)


def px_per_count(ac, zoom, final_zoom):
    hip, ads = np.array(ac["px_per_count_hip"], float), np.array(ac["px_per_count_ads"], float)
    k = 0.0 if final_zoom <= 1 else min(1.0, max(0.0, (zoom - 1) / (final_zoom - 1)))
    return hip + (ads - hip) * k


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sens", type=float, default=1.0, help="mitigation strength, 1 = cancel the measured climb, 0 = off")
    p.add_argument("--x", action="store_true", help="also cancel horizontal drift (default vertical only)")
    p.add_argument("--size", "--crop", dest="size", type=int, nargs=2, metavar=("H", "W"), default=(640, 640),
                   help="capture region centred on the screen")
    p.add_argument("--down", type=int, default=2, help="downscale before the FFTs")
    p.add_argument("--grid", type=int, nargs=2, metavar=("ROWS", "COLS"), default=(16, 16))
    p.add_argument("--min-conf", type=float, default=0.2)
    p.add_argument("--delay-ms", type=float, default=6.0, help="mouse count -> screen delay")
    p.add_argument("--spike-px", type=float, default=2.0, help="min upward residual over 15 ms that counts as a shot (raised automatically above the noise measured while not firing)")
    p.add_argument("--min-spikes", type=int, default=3, help="regular spikes before mitigation engages")
    p.add_argument("--min-fit", type=float, default=0.0, help="also require this sine fit (0..1) to engage")
    p.add_argument("--scale", type=float, default=1.0, help="window scale")
    args = p.parse_args()

    cfg = json.loads((ROOT / "config" / "cfg.json").read_text())
    ac = cfg["targeting_settings"]["aim_controller"]
    final_zoom = cfg["targeting_settings"]["zoom"]
    sx, sy = bootstrap.get_screen_dims(cfg)
    size = tuple(args.size)
    camera = bootstrap.create_camera((sx, sy), size)
    flow = TileFlow(size, args.down, tuple(args.grid), args.min_conf)
    if min(flow.th, flow.tw) < 12:
        print(f"warning: tiles are {flow.th}x{flow.tw} px; use a smaller --grid or --down", file=sys.stderr)
    inputs = InputDetector()
    det = RecoilDetector(spike_px=args.spike_px, min_spikes=args.min_spikes, min_fit=args.min_fit)

    counts = CameraLog(keep_s=5.0)        # every count that turns the camera: hand + our pulls
    mover = bootstrap.create_mousemover(cfg) if args.sens else None
    if mover is not None:
        mover.on_emit = lambda x, y: counts.add(time.perf_counter_ns(), x, y)
    reader = start_user_mouse_reader(lambda t, x, y: counts.add(t, x, y))
    if reader is None:
        print("warning: physical mouse not readable; your own movement will read as recoil", file=sys.stderr)
    delay_ns = int(args.delay_ms * 1e6)

    trace = deque(maxlen=400)             # (window sum up px, spike, engaged)
    prev_t = prev_c = None
    last_spikes = 0
    pinned = False
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame = camera.grab()
            t_ns = time.perf_counter_ns()
            if frame is None:
                if cv2.waitKey(1) in (27, ord("q")):
                    break
                continue
            res = flow.update(frame if isinstance(frame, cp.ndarray) else cp.asarray(frame))
            c = counts.until(t_ns - delay_ns)
            zoom = final_zoom if inputs.is_rmb_pressed else 1.0
            f = px_per_count(ac, zoom, final_zoom)
            if res is None or prev_t is None:
                prev_t, prev_c = t_ns, c
                continue
            dt = (t_ns - prev_t) / 1e9
            turn = res[0]
            explained = ((c[0] - prev_c[0]) * f[0], (c[1] - prev_c[1]) * f[1])
            resid = (turn[0] - explained[0], turn[1] - explained[1])
            prev_t, prev_c = t_ns, c

            firing = inputs.is_lmb_pressed
            det.update(t_ns / 1e9, resid, firing)
            pull = (0.0, 0.0)
            if det.engaged and mover is not None:
                # cancel the net climb: counts opposite to the drift, per this frame
                pull = (-args.sens * det.rate[0] * dt / f[0] if args.x else 0.0,
                        -args.sens * det.rate[1] * dt / f[1])
                mover.move_counts(*pull)

            spike = len(det.spikes) > last_spikes
            last_spikes = len(det.spikes)
            trace.append((-det.window_sum(t_ns / 1e9) if firing else 0.0, spike, det.engaged))

            # draw
            W, H = int(640 * args.scale), int(260 * args.scale)
            img = np.zeros((H, W, 3), np.uint8)
            tr = np.array([r[0] for r in trace])
            lim = max(3 * det.threshold(), float(np.abs(tr).max()) if len(tr) else 0)
            mid = H // 2 + 30
            ys = lambda v: int(mid - v / lim * (H // 2 - 40))
            xs = np.linspace(0, W - 1, len(trace)).astype(int)
            for i, (_, _, eng) in enumerate(trace):
                if eng:
                    cv2.line(img, (xs[i], 60), (xs[i], H - 1), (40, 70, 40), 1)
            cv2.line(img, (0, mid), (W, mid), (70, 70, 70), 1)
            cv2.line(img, (0, ys(det.threshold())), (W, ys(det.threshold())), (0, 0, 140), 1)
            if len(tr) > 1:
                pts = np.stack([xs, [ys(v) for v in tr]], 1).reshape(-1, 1, 2)
                cv2.polylines(img, [pts], False, (230, 160, 0), 1, cv2.LINE_AA)
            for i, (v, sp, _) in enumerate(trace):
                if sp:
                    cv2.circle(img, (xs[i], ys(max(v, det.threshold()))), 4, (0, 220, 255), -1)
            rpm = 60.0 / det.period if det.period else 0.0
            state = "ENGAGED" if det.engaged else ("firing" if firing else "idle")
            lines = [f"{state}   spikes {len(det.spikes)}   rpm {rpm:5.0f}   sine fit {det.fit:.2f}",
                     f"net climb {det.rate[0]:+6.1f}, {det.rate[1]:+6.1f} px/s   pull {pull[0]:+.2f}, {pull[1]:+.2f} counts/frame"
                     f"   sens {args.sens:g}   zoom {zoom:g}",
                     f"residual up px per 15 ms (threshold red {det.threshold():.1f}, noise {det.noise:.2f} px/frame, +/-{lim:.0f})   resid now {resid[0]:+.1f}, {resid[1]:+.1f}"]
            for j, text in enumerate(lines):
                for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                    cv2.putText(img, text, (8, 18 + 18 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * args.scale, col, th, cv2.LINE_AA)
            cv2.imshow(WINDOW, img)
            pinned = pinned or keep_above(WINDOW)
            if cv2.waitKey(1) in (27, ord("q")):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if reader is not None:
            reader.stop()
        if mover is not None and hasattr(mover, "stop"):
            mover.stop()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

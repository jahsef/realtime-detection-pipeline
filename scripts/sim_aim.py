"""Closed-loop aim simulator built from `aimbot.py --record` sessions.

Target paths: every ADS stretch where one track stays on screen (no firing, box not clipped) becomes
a path in camera-independent px: aim point on screen + px_per_count * camera counts visible at grab
(bot + physical mouse, delay_ms late). Smoothed over 5 frames for the truth; what smoothing removed is
replayed as the measurement noise on the same frames.

Loop, per path: frames at the recorded grab times; the controller sees truth - camera + noise and
queues counts 2.3 ms after the grab (recorded grab->aim); a real DeltaDrain hands them out every
1.1 ms (recorded tick); counts are on screen delay_ms after they go out. Optionally the recorded
physical mouse movement is replayed as a disturbance (it was the user reacting to the old bot, so
treat it as realistic hand noise, not as intent).

Score: on-screen error |truth - camera| sampled every tick, skipping the first `--settle-ms` of each
path (acquisition): RMS, p90, and the share of time on the head (within 0.12 box heights).

    python scripts/sim_aim.py datasets/recordings/*/            # score legacy vs the cfg controller
    python scripts/sim_aim.py datasets/recordings/*/ --tune     # coordinate search of the new one
"""
import argparse
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.aimbot.data_parsing.aim_controller import DEFAULTS, AimController, CameraLog  # noqa: E402
from src.aimbot.input.mousemover import DeltaDrain, MouseMover  # noqa: E402

TICK_NS = 1_100_000
PROC_NS = 2_300_000


# ---------------------------------------------------------------- reconstruction

def load_paths(sessions, f_xy, delay_ms, min_frames=60, smooth=5):
    paths = []
    for d in map(Path, sessions):
        meta = json.loads((d / "meta.json").read_text())
        F = [json.loads(l) for l in open(d / "frames.jsonl")]
        B = np.loadtxt(d / "bot_mouse.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        U = np.loadtxt(d / "user_mouse.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        M = np.vstack([B, U]); M = M[np.argsort(M[:, 0], kind="stable")]
        mt, mx, my = M[:, 0], np.r_[0, np.cumsum(M[:, 1])], np.r_[0, np.cumsum(M[:, 2])]
        hc = meta["cfg"]["targeting_settings"]["base_head_offset"]
        zmax = max(f["zoom"] for f in F)
        sens = meta["cfg"]["sensitivity_settings"]

        def flush(seg):
            if len(seg) < min_frames:
                return
            t = np.array([s[0] for s in seg]); P = np.array([s[1] for s in seg]); h = np.array([s[2] for s in seg])
            j = np.searchsorted(mt, t - delay_ms * 1e6, side="right")
            world = P + np.stack([f_xy[0] * mx[j], f_xy[1] * my[j]], 1)
            world -= world[0] - P[0]  # sim starts with the camera at 0: first frame shows the recorded error
            k = np.ones(smooth) / smooth
            truth = np.stack([np.convolve(np.pad(world[:, a], smooth // 2, mode="edge"), k, "valid") for a in (0, 1)], 1)
            ua = np.searchsorted(U[:, 0], t[0]); ub = np.searchsorted(U[:, 0], t[-1])
            paths.append(dict(session=d.name, t=t, truth=truth, noise=world - truth, h=float(np.median(h)),
                              user=U[ua:ub].copy(), sens=sens))

        open_segs = {}  # track id -> rows of consecutive usable frames
        prev_i = None
        for f in F:
            usable = f["rmb"] and not f["lmb"] and abs(f["zoom"] - zmax) < 0.01 * zmax
            if prev_i is not None and f["i"] != prev_i + 1:
                usable_cont = False
            else:
                usable_cont = True
            prev_i = f["i"]
            seen = set()
            if usable and usable_cont:
                T = np.array(f["tracks"]).reshape(-1, 10)
                for x1, y1, x2, y2, tid, *_ , in T[T[:, 6] == 0]:
                    bh = y2 - y1
                    if not (x1 > 5 and y1 > 5 and x2 < 635 and y2 < 635 and bh >= 10):
                        continue
                    seg = open_segs.get(tid)
                    if seg and abs(bh - seg[-1][2]) >= 0.25 * bh:
                        continue
                    open_segs.setdefault(tid, []).append(
                        (f["t_grab"], ((x1 + x2) / 2 - 320, (y1 + y2) / 2 - hc * bh - 320), bh))
                    seen.add(tid)
            for tid in [k for k in open_segs if k not in seen]:
                flush(open_segs.pop(tid))
        for seg in open_segs.values():
            flush(seg)
    return paths


# ---------------------------------------------------------------- simulation

class Legacy:
    """Today's bot: measured error -> sensitivity curve -> counts."""

    def __init__(self, sens):
        self.m = MouseMover(sens["overall_sens"], sens["sens_scaling"], sens["max_deltas"], 0, 0, 0)

    def update(self, t, err, *a, **k):
        ex, ey = round(err[0]), round(err[1])
        if abs(ex) >= self.m.max_deltas or abs(ey) >= self.m.max_deltas:
            return 0.0, 0.0
        return self.m._scale_delta(ex), self.m._scale_delta(ey)


def simulate(path, make_ctrl, f_true, delay_ms, user=True, ctrl_sees_user=True, settle_ms=100, on_target=False):
    """on_target: start with the crosshair on the target (scores tracking alone); otherwise at the
    recorded offset (acquisition + tracking)."""
    t, truth, noise = path["t"], path["truth"], path["noise"]
    if on_target:
        truth = truth - truth[0]
    D = int(delay_ms * 1e6)
    phys = CameraLog(keep_s=5)            # every count that moved the view
    seen = phys if ctrl_sees_user else CameraLog(keep_s=5)
    hand = CameraLog(keep_s=5) if ctrl_sees_user else None
    drain = DeltaDrain(drain_alpha=path.get("drain_alpha", 0.25), min_step_px=1.0)
    ctrl = make_ctrl(seen, drain, hand)
    U = path["user"] if user else np.zeros((0, 3), np.int64)
    ui = 0
    t0, t_end = int(t[0]), int(t[-1])
    frame_i, pending_cmd = 0, None
    errs, cmds = [], []
    now = t0
    while now <= t_end:
        # user counts up to now
        while ui < len(U) and U[ui, 0] <= now:
            phys.add(int(U[ui, 0]), float(U[ui, 1]), float(U[ui, 2]))
            if hand is not None:
                hand.add(int(U[ui, 0]), float(U[ui, 1]), float(U[ui, 2]))
            ui += 1
        # frame grab
        while frame_i < len(t) and t[frame_i] <= now:
            cx, cy = phys.until(int(t[frame_i]) - D)
            err = (truth[frame_i, 0] - f_true[0] * cx + noise[frame_i, 0],
                   truth[frame_i, 1] - f_true[1] * cy + noise[frame_i, 1])
            pending_cmd = (int(t[frame_i]) + PROC_NS, int(t[frame_i]), err)
            frame_i += 1
        if pending_cmd and pending_cmd[0] <= now:
            dx, dy = ctrl.update(pending_cmd[1], pending_cmd[2], 1, 1.4)
            drain.add(dx, dy)
            if now - t0 >= settle_ms * 1e6:
                cmds.append((dx, dy))
            pending_cmd = None
        sx, sy = drain.tick()
        if sx or sy:
            phys.add(now, float(sx), float(sy))
            if seen is not phys:
                seen.add(now, float(sx), float(sy))
        if now - t0 >= settle_ms * 1e6:
            k = min(np.searchsorted(t, now, side="right") - 1, len(t) - 2)
            a = (now - t[k]) / max(1, t[k + 1] - t[k])
            tx = truth[k, 0] + a * (truth[k + 1, 0] - truth[k, 0])
            ty = truth[k, 1] + a * (truth[k + 1, 1] - truth[k, 1])
            cx, cy = phys.until(now - D)
            errs.append((tx - f_true[0] * cx, ty - f_true[1] * cy))
        now += TICK_NS
    simulate.last_cmds = np.array(cmds).reshape(-1, 2)
    return np.array(errs).reshape(-1, 2)


def controller_factory(kind, params, f_ctrl, carry=None):
    """carry: dict shared across paths so the live delay estimate persists, as it does in the bot."""
    def make(camera, drain, hand):
        if kind == "legacy":
            return Legacy(params)
        p = dict(params, px_per_count_hip=f_ctrl, px_per_count_ads=f_ctrl)
        c = AimController(p, camera, base_zoom=1.4, ads_zoom=1.4, hand=hand)
        c.pending_counts = lambda: drain.pending
        if carry is not None:
            if carry:
                c.delay_ns, c._dscore, c._dn = carry["d"], carry["s"], carry["n"]
            carry["ctrl"] = c
        return c
    return make


def _save_carry(carry):
    if carry is not None and "ctrl" in carry:
        c = carry.pop("ctrl")
        carry.update(d=c.delay_ns, s=c._dscore, n=c._dn)


def score(paths, kind, params, f_true, f_ctrl, delay_true, user=True, ctrl_sees_user=True):
    """Tracking: start on target, score after 50 ms. Acquisition: start at the recorded offset, time
    until within head radius (0.12 box heights) for 3 ticks running."""
    onhead, n, allerr, acq, never, jerk = 0, 0, [], [], 0, []
    carry = {}
    for p in paths:
        e = simulate(p, controller_factory(kind, params, f_ctrl, carry), f_true, delay_true, user, ctrl_sees_user,
                     settle_ms=50, on_target=True)
        _save_carry(carry)
        cm = simulate.last_cmds
        if len(cm) > 2:
            jerk.append(np.hypot(*np.diff(cm, axis=0).T))
        if len(e):
            m = np.hypot(e[:, 0], e[:, 1])
            allerr.append(m)
            onhead += int((m < 0.12 * p["h"]).sum()); n += len(m)
        e0 = simulate(p, controller_factory(kind, params, f_ctrl, carry), f_true, delay_true, user, ctrl_sees_user,
                      settle_ms=0, on_target=False)
        _save_carry(carry)
        m0 = np.hypot(e0[:, 0], e0[:, 1]) < max(0.12 * p["h"], 1.5)
        run = np.convolve(m0.astype(int), np.ones(3, int), "valid") == 3
        if run.any():
            acq.append(np.argmax(run) * TICK_NS / 1e6)
        else:
            never += 1
    m = np.concatenate(allerr)
    return dict(rms=float(np.sqrt(np.mean(m ** 2))), median=float(np.median(m)), p90=float(np.percentile(m, 90)),
                onhead=onhead / max(n, 1), acq_ms=float(np.median(acq)) if acq else float("nan"),
                never=never / len(paths), delay_ms=carry.get("d", 0) / 1e6,
                # frame-to-frame change of the command while tracking, counts: the micro flicks
                jerk_p99=float(np.percentile(np.concatenate(jerk), 99)) if jerk else float("nan"),
                jerk_rms=float(np.sqrt(np.mean(np.concatenate(jerk) ** 2))) if jerk else float("nan"))


def _job(a):
    return score(*a)


DEFAULT = dict(DEFAULTS, lead_scale=0.0)  # no bullet lead in the sim: paths carry no distance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--f", type=float, nargs=2, default=(0.289, 0.312), help="px per count used for reconstruction and the sim")
    ap.add_argument("--delay-ms", type=float, default=6.0)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--params", type=str, help="json of controller params to score")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    f = tuple(args.f)
    paths = load_paths(args.sessions, f, args.delay_ms)
    dur = sum((p["t"][-1] - p["t"][0]) / 1e9 for p in paths)
    print(f"{len(paths)} target paths, {dur:.1f} s; median box h {np.median([p['h'] for p in paths]):.0f} px")
    params = dict(DEFAULT, **(json.loads(args.params) if args.params else {}))

    with ProcessPoolExecutor(args.jobs) as ex:
        if args.tune:
            grid = dict(tau_s=[0.0, 0.005, 0.01, 0.02, 0.04, 0.08], lookahead_extra_ms=[-2.0, 0.0, 2.0, 4.0, 6.0],
                        hand_offset_tau_s=[0.1, 0.25, 0.5, 1.0],
                        accel_px_s2=[300.0, 1000.0, 3000.0, 10000.0, 30000.0], meas_px=[0.3, 0.6, 1.0, 2.0, 4.0],
                        ki=[0.0, 2.0, 5.0, 10.0, 20.0], i_zone_px=[3.0, 5.0, 8.0, 15.0])
            best = copy.deepcopy(params)
            for rnd in range(2):
                for k, vals in grid.items():
                    jobs = [(paths, "new", dict(best, **{k: v}), f, f, args.delay_ms) for v in vals]
                    res = list(ex.map(_job, jobs))
                    # tracking rms, plus acquisition: 1 px per 50 ms median, 1 px per 10% never acquired
                    obj = [r["rms"] + r["acq_ms"] / 50 + r["never"] * 10 for r in res]
                    i = int(np.argmin(obj))
                    print(f"round {rnd} {k}: " + "  ".join(f"{v:g}:{o:.2f}" for v, o in zip(vals, obj)) + f"  -> {vals[i]:g}")
                    best[k] = vals[i]
            params = best
            print("tuned:", json.dumps(params))

        sens = paths[0]["sens"]
        f_lo, f_hi = (f[0] * 0.8, f[1] * 0.8), (f[0] * 1.2, f[1] * 1.2)
        soft = dict(params, tau_s=0.01)
        rows = [
            ("legacy (today's bot)", "legacy", sens, f, True, True),
            ("legacy, no hand movement", "legacy", sens, f, False, True),
            ("new", "new", params, f, True, True),
            ("new, no hand movement", "new", params, f, False, True),
            ("new, mouse not readable (Windows)", "new", params, f, True, False),
            ("new, px/count 20% low", "new", params, f_lo, True, True),
            ("new, px/count 20% high", "new", params, f_hi, True, True),
            ("new, tau 10 ms (softer)", "new", soft, f, True, True),
        ]
        jobs = [(paths, kind, p, f, fc, args.delay_ms, user, seen) for _, kind, p, fc, user, seen in rows]
        res = list(ex.map(_job, jobs))
    print(f"\n{'':36s} {'tracking error px':>27s}  {'acquisition':>22s}")
    print(f"{'':36s} {'rms':>6s} {'median':>7s} {'p90':>6s} {'on head':>8s}  {'median ms':>10s} {'never':>6s}")
    for (name, *_), r in zip(rows, res):
        print(f"{name:36s} {r['rms']:6.2f} {r['median']:7.2f} {r['p90']:6.2f} {r['onhead']:8.1%}  {r['acq_ms']:10.0f} {r['never']:6.0%}")


if __name__ == "__main__":
    main()

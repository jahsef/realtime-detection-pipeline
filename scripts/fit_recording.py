"""Fit the aim controller's camera constants from `aimbot.py --record` sessions.

For every pair of consecutive frames where one enemy track stays on screen:
    box shift = -px_per_count * (bot + physical mouse counts sent between the two grabs, delay ms late)
                + the target's own movement
Fitted through the origin with outlier trimming, for every candidate delay; the delay with the best fit
wins. Separately for hip fire (zoom 1) and full ADS zoom; frames mid zoom are skipped. Also prints how
much boxes jitter while the camera is still (the controller's meas_px).

Re-run after changing in-game sensitivity, FOV, resolution or window mode, and put the printed values in
targeting_settings.aim_controller. Recoil pulls are in the bot's counts but cancel an unseen kick, so
record without firing for the cleanest fit.

Move the mouse yourself while ADS. When the bot makes nearly all the camera movement it is reacting to the
scene (your own bobbing, jumps and slopes shift every box together, and it follows), so its counts are not
independent of the box motion and the fit reads low; a session where the new controller tracked well and
the hand stayed still gave y 0.19 against 0.30 from hand-driven sessions. The script warns when the hand's
share of the camera movement is under 20% on an axis.

    python scripts/fit_recording.py datasets/recordings/20261228_010809 datasets/recordings/20261228_011335
"""
import argparse
import json
from pathlib import Path

import numpy as np


def frame_pairs(sessions, source=("bot_mouse.csv", "user_mouse.csv")):
    """(t0, t1, dx, dy, box h, zoom class 0 hip / 1 ads, session index) per same-track frame pair,
    and each session's cumulative camera counts from the files in `source`."""
    pairs, mice = [], []
    for si, d in enumerate(map(Path, sessions)):
        F = [json.loads(l) for l in open(d / "frames.jsonl")]
        M = np.vstack([np.loadtxt(d / fn, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2).reshape(-1, 3)
                       for fn in source])
        M = M[np.argsort(M[:, 0], kind="stable")]
        mice.append((M[:, 0], np.r_[0, np.cumsum(M[:, 1])], np.r_[0, np.cumsum(M[:, 2])]))
        zmax = max(f["zoom"] for f in F)
        prev = None
        for f in F:
            T = np.array(f["tracks"]).reshape(-1, 10)
            cur = {int(r[4]): r for r in T[T[:, 6] == 0]}
            if prev is not None and f["i"] == prev[0] + 1:
                z = 1 if abs(f["zoom"] - zmax) < 0.01 * zmax else 0 if f["zoom"] <= 1.001 else -1
                for tid, r in cur.items():
                    p = prev[2].get(tid)
                    h = r[3] - r[1]
                    if (p is None or z < 0 or h < 12 or min(r[0], r[1]) < 5 or max(r[2], r[3]) > 635
                            or abs(h - (p[3] - p[1])) > 0.25 * h):
                        continue
                    pairs.append((prev[1], f["t_grab"], (r[0] + r[2] - p[0] - p[2]) / 2, r[1] - p[1], h, z, si))
            prev = (f["i"], f["t_grab"], cur)
    return np.array(pairs).reshape(-1, 7), mice


def counts_between(P, mice, delay_ms):
    cx, cy = np.zeros(len(P)), np.zeros(len(P))
    si = P[:, 6].astype(int)
    for s, (t, X, Y) in enumerate(mice):
        m = si == s
        a = np.searchsorted(t, P[m, 0] - delay_ms * 1e6, side="right")
        b = np.searchsorted(t, P[m, 1] - delay_ms * 1e6, side="right")
        cx[m], cy[m] = X[b] - X[a], Y[b] - Y[a]
    return cx, cy


def fit_through_origin(c, b):
    """Least squares b = k c, refitted 5 times without residuals beyond 4 robust sigmas.
    Returns (k, r2 on the kept pairs)."""
    m = c != 0
    c, b = c[m], b[m]
    if len(c) < 20:
        return float("nan"), float("nan")
    keep = np.ones(len(c), bool)
    for _ in range(5):
        k = (c[keep] @ b[keep]) / (c[keep] @ c[keep])
        r = b - k * c
        keep = np.abs(r) < 4 * 1.4826 * (np.median(np.abs(r[keep])) + 1e-9)
    r = b[keep] - k * c[keep]
    return float(k), float(1 - (r @ r) / (b[keep] @ b[keep]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--max-delay-ms", type=float, default=30.0)
    args = ap.parse_args()
    P, mice = frame_pairs(args.sessions)
    print(f"{len(P)} same-track frame pairs: hip {int((P[:, 5] == 0).sum())}, ADS {int((P[:, 5] == 1).sum())}")
    out = {}
    for zc, name in ((1, "ads"), (0, "hip")):
        S = P[P[:, 5] == zc]
        if len(S) < 200:
            print(f"\n{name}: too few pairs ({len(S)}), skipped")
            continue
        best = None
        for D in np.arange(0.0, args.max_delay_ms + 0.1, 1.0):
            cx, cy = counts_between(S, mice, D)
            kx, r2x = fit_through_origin(cx, S[:, 2])
            ky, r2y = fit_through_origin(cy, S[:, 3])
            if best is None or r2x + r2y > best[0]:
                best = (r2x + r2y, D, -kx, -ky, r2x, r2y)
        _, D, fx, fy, r2x, r2y = best
        out[name] = (D, fx, fy)
        print(f"\n{name}: delay {D:.0f} ms, px per count x {fx:.3f} (R2 {r2x:.2f}) y {fy:.3f} (R2 {r2y:.2f})")
        _, hand = frame_pairs(args.sessions, source=("user_mouse.csv",))
        hx, hy = counts_between(S, hand, D)
        cx, cy = counts_between(S, mice, D)
        for ax, h, c in (("x", hx, cx), ("y", hy, cy)):
            share = np.abs(h).sum() / max(np.abs(c).sum(), 1)
            if share < 0.2:
                print(f"  WARNING: your hand made only {share:.0%} of the {ax} camera movement here; the bot's own "
                      f"moves follow the scene, so this {ax} value is likely low. Move the mouse yourself while ADS.")
        cx, cy = counts_between(S, mice, D)
        still = (cx == 0) & (cy == 0)
        if still.sum() >= 30:
            mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
            print(f"  box jitter with the camera still ({int(still.sum())} pairs): frame-to-frame shift MAD "
                  f"x {mad(S[still, 2]):.2f} px, top edge {mad(S[still, 3]):.2f} px")
    if out:
        print("\ntargeting_settings.aim_controller:")
        if "hip" in out:
            print(f'    "px_per_count_hip": [{out["hip"][1]:.3f}, {out["hip"][2]:.3f}],')
        if "ads" in out:
            print(f'    "px_per_count_ads": [{out["ads"][1]:.3f}, {out["ads"][2]:.3f}],')
            print(f'    "delay_ms": {out["ads"][0]:.1f},')


if __name__ == "__main__":
    main()

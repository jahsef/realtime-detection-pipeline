"""DEMO: camera turn estimated from the image alone (no mouse input), shown live in game.

Each frame is greyed, downscaled by --down and split into a --grid of tiles. Every tile's shift
since the previous frame comes from phase correlation (batched FFTs on the GPU), with a sub-pixel
peak fit and the peak height as confidence. The camera turn is the confidence-weighted median of
the tile shifts, negated (content moving left = camera turning right), so tiles that are fixed to
the screen (gun model, HUD, reticle: they vote 0) or follow a moving player are outvoted as long as
most of the frame is background.

Window (always on top):
  tiles     arrow per tile (direction; length grows with sqrt of speed, dot = under 0.2 px):
            green = agrees with the consensus: within 30 deg of its direction at 1/--down-ratio..--up-ratio x its speed (default 1/2..8x)
            (or within --still-px of it, whichever is looser)
            (edge tiles legitimately move up to ~1.7x the centre under a pure turn at 80 deg FOV,
            near objects more under strafing), or both under 0.5 px; smoothed over frames with
            hysteresis. red = disagrees, labelled with why: A = direction > 30 deg off,
            S- = under 1/--down-ratio x the turn speed, S+ = over --up-ratio x.
            blue-grey "0" = static tile left out of the estimate (screen-fixed: gun, HUD), which
            happens whenever at least a third of the voting tiles are moving
            grey = too little texture to vote
  centre    big yellow arrow = camera turn
  text      turn in capture px/frame and px/s, approx deg/s (cfg FOV, zoom while RMB is held),
            fraction of tiles agreeing, estimator time
  bottom    trace of recent turn speed: x red, y blue

    python scripts/demo_camera_flow.py [--size 1080 1920 | --crop 640 640] [--down 4] [--grid 24 32]

--crop / --size: capture region, always centred on the screen (--crop 640 640 = what the bot sees).

Recording (for recoil analysis: image turn vs your mouse while firing):
    python scripts/demo_camera_flow.py --record [DIR] [--label ak_ads_wall] [--record-tiles] [--record-fps 5] [--no-window]
writes datasets/flow_recordings/<timestamp>[_<label>]/ (or DIR):
  frames.jsonl    per frame: t_grab (perf_counter_ns), rmb, lmb, zoom, turn [x, y] (capture px,
                  camera turn = -content shift), voting / agree / static tile counts, est_ms;
                  with --record-tiles also every tile's content shift (downscaled px) and peak height
  user_mouse.csv  physical mouse counts (t_ns, dx, dy), same clock
  meta.json       args, capture size, zoom, sensitivity settings
  frames/*.png    the capture at --record-fps (0 = none)
--no-window records without drawing anything (less load on the game).

q / Esc quits (window), Ctrl+C otherwise. Run it instead of the bot (both open a screen-share session).
"""
# DEMO: not a maintained tool; the estimator would move into the pipeline if it proves useful.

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
from src.aimbot.input.inputdetector import InputDetector  # noqa: E402
from scripts._topmost import keep_above  # noqa: E402
from src.aimbot.utils.camera_flow import TileFlow, weighted_median  # noqa: E402,F401
from src.aimbot.input.user_mouse import start_user_mouse_reader  # noqa: E402
from src.aimbot.utils.recorder import Recorder  # noqa: E402

WINDOW = "camera turn from image"
def _rule_errors(shifts, ref, still=3.0, max_angle=30.0, up=8.0, down=2.0):
    """Per tile: direction error and speed error, each as a multiple of its allowed slack (<= 1 ok).
    Speed slack is a ratio band [1/down, up] of the consensus speed, but never tighter than `still`
    px either way, so slow turns aren't judged on sub-pixel noise. When the consensus itself is
    under `still` px, only the vector distance to it counts."""
    n = np.hypot(*shifts.T)
    rn = float(np.hypot(*ref))
    if rn < still:
        return np.zeros_like(n), np.hypot(*(shifts - ref).T) / still * np.sign(n - rn + 1e-12)
    cos = (shifts @ ref) / (np.maximum(n, 1e-9) * rn)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1))) / max_angle
    ang = np.where(n < still, 0.0, ang)  # a near-still tile's direction is noise; speed judges it
    over = (n - rn) / max(still, (up - 1) * rn)
    under = (rn - n) / max(still, (1 - 1 / down) * rn)
    spd = np.where(n >= rn, over, -under)  # signed: + too fast, - too slow
    return ang, spd


def reasons(shifts, ref, **kw):
    """Per tile, which rule it fails worst: 'A' direction, 'S-' too slow, 'S+' too fast."""
    ang, spd = _rule_errors(shifts, ref, **kw)
    return np.where(ang >= np.abs(spd), "A", np.where(spd < 0, "S-", "S+"))


def disagreement(shifts, ref, **kw):
    """Per tile, distance from the consensus as a multiple of the allowed slack (<= 1 agrees):
    direction within 30 deg and speed within [1/down, up] x the consensus or `still` px, whichever
    is looser. Speed is judged loosely because a pure turn moves edge pixels further than centre
    ones (~1.7x at the edge of an 80 deg FOV) and strafing moves near objects further than far ones."""
    ang, spd = _rule_errors(shifts, ref, **kw)
    return np.maximum(ang, np.abs(spd))


def arrow(img, p, vec, color, base, thick=1):
    """Direction arrow whose length is base * (1 + sqrt(speed)), so slow turns still read; a dot
    when the vector is under 0.2 px."""
    n = float(np.hypot(*vec))
    c = (int(p[0]), int(p[1]))
    if n < 0.2:
        cv2.circle(img, c, max(2, thick + 1), color, -1, cv2.LINE_AA)
        return
    length = base * (1 + math.sqrt(n))
    q = (int(p[0] + vec[0] / n * length), int(p[1] + vec[1] / n * length))
    cv2.arrowedLine(img, c, q, color, thick, cv2.LINE_AA, tipLength=0.3)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--size", "--crop", dest="size", type=int, nargs=2, metavar=("H", "W"),
                   help="capture region centred on the screen (default full screen)")
    p.add_argument("--down", type=int, default=4, help="downscale factor before the FFTs")
    p.add_argument("--grid", type=int, nargs=2, metavar=("ROWS", "COLS"), default=(24, 32))
    p.add_argument("--min-conf", type=float, default=0.2, help="tiles below this peak height don't vote")
    p.add_argument("--up-ratio", type=float, default=8.0, help="S+ past this multiple of the turn speed")
    p.add_argument("--down-ratio", type=float, default=2.0, help="S- under 1/this of the turn speed")
    p.add_argument("--record", nargs="?", const="", metavar="DIR", help="record flow + mouse (see top)")
    p.add_argument("--record-tiles", action="store_true", help="also record every tile's shift")
    p.add_argument("--label", default=None, help="label for the recording, e.g. ak_ads_wall (meta + folder name)")
    p.add_argument("--record-fps", type=float, default=5.0, help="captured images per second, 0 = none")
    p.add_argument("--no-window", action="store_true", help="record without the window")
    p.add_argument("--still-px", type=float, default=3.0, help="speed slack floor, downscaled px")
    p.add_argument("--scale", type=float, default=1.5, help="display scale of the downscaled frame")
    args = p.parse_args()

    cfg = json.loads((ROOT / "config" / "cfg.json").read_text())
    sx, sy = bootstrap.get_screen_dims(cfg)
    size = tuple(args.size) if args.size else (sy, sx)
    camera = bootstrap.create_camera((sx, sy), size)
    flow = TileFlow(size, args.down, tuple(args.grid), args.min_conf)
    if min(flow.th, flow.tw) < 12:
        print(f"warning: tiles are {flow.th}x{flow.tw} px after --down {args.down}; phase correlation "
              f"gets unreliable under ~12 px, use a smaller --grid or --down", file=sys.stderr)
    rmb = InputDetector()
    hfov = math.radians(80)  # targetselector.FOV_DEGREES
    final_zoom = cfg["targeting_settings"]["zoom"]

    rec = reader = None
    if args.record is not None:
        name = time.strftime("%Y%m%d_%H%M%S")
        if args.label:
            name += "_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in args.label)[:60]
        out = Path(args.record) if args.record else ROOT / "datasets" / "flow_recordings" / name
        rec = Recorder(out, dict(script="demo_camera_flow", label=args.label, args=vars(args), capture_hw=size, screen_xy=(sx, sy),
                                 tile_hw=(flow.th, flow.tw), hfov_deg=80, final_zoom=final_zoom,
                                 sensitivity_settings=cfg["sensitivity_settings"],
                                 aim_controller=cfg["targeting_settings"].get("aim_controller")),
                       image_fps=args.record_fps)
        reader = start_user_mouse_reader(rec.user_counts)
        print(f"recording to {out}", file=sys.stderr)
    window = not args.no_window
    frame_i = 0
    focal_1x = (sx / 2) / math.tan(hfov / 2)  # screen px per radian at the centre, zoom 1

    trace = deque(maxlen=300)
    n_tiles = args.grid[0] * args.grid[1]
    err_ema = np.zeros(n_tiles)          # smoothed disagreement / tolerance per tile
    red = np.zeros(n_tiles, dtype=bool)  # hysteresis state
    last_t, fps = time.perf_counter(), 0.0
    if window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    pinned = False
    try:
        while True:
            frame = camera.grab()
            t_grab = time.perf_counter_ns()
            if frame is None:
                if window and cv2.waitKey(1) in (27, ord("q")):
                    break
                continue
            now = time.perf_counter()
            fps += 0.1 * (1.0 / max(now - last_t, 1e-4) - fps)
            last_t = now
            t0 = time.perf_counter()
            res = flow.update(frame if isinstance(frame, cp.ndarray) else cp.asarray(frame))
            est_ms = (time.perf_counter() - t0) * 1e3
            if res is None:
                continue
            turn, shifts, conf, static = res
            rule = dict(still=args.still_px, up=args.up_ratio, down=args.down_ratio)
            trace.append(turn)
            content = -turn / args.down  # consensus content shift, downscaled px
            voting = (conf >= args.min_conf) & ~static
            err = disagreement(shifts, content, **rule)
            err_ema += 0.3 * (np.where(voting, err, 0.0) - err_ema)
            red = np.where(red, err_ema > 0.8, err_ema > 1.25) & voting  # flip only past a margin
            rmb_down = rmb.is_rmb_pressed
            zoom = final_zoom if rmb_down else 1.0

            if rec is not None:
                frame_i += 1
                r = dict(i=frame_i, t_grab=t_grab, rmb=rmb_down, lmb=rmb.is_lmb_pressed, zoom=zoom,
                         turn=[round(float(turn[0]), 3), round(float(turn[1]), 3)],
                         voting=int(voting.sum()), agree=int((voting & ~red).sum()), static=int(static.sum()),
                         est_ms=round(est_ms, 3))
                if args.record_tiles:
                    r["tiles"] = np.round(shifts, 2).ravel().tolist()
                    r["conf"] = np.round(conf, 3).tolist()
                r["img"] = rec.image(frame_i, t_grab, frame) or None
                rec.frame(r)
            if not window:
                continue

            g = cp.asnumpy(flow.grey)
            view = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            view = cv2.resize(view, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_LINEAR)
            s = args.scale
            why = reasons(shifts, content, **rule)
            for i, (d, c) in enumerate(zip(shifts, conf)):
                r_, c_ = divmod(i, flow.gw)
                ctr = ((c_ + 0.5) * flow.tw * s, (r_ + 0.5) * flow.th * s)
                cv2.rectangle(view, (int(c_ * flow.tw * s), int(r_ * flow.th * s)),
                              (int((c_ + 1) * flow.tw * s) - 1, int((r_ + 1) * flow.th * s) - 1), (60, 60, 60), 1)
                color = ((160, 120, 90) if static[i] else (120, 120, 120) if not voting[i]
                         else (0, 0, 230) if red[i] else (0, 200, 0))
                arrow(view, ctr, -d, color, 5 * s, 1)  # drawn as camera turn, like the big arrow
                if static[i]:
                    why_i = "0"
                elif red[i] and why[i]:
                    why_i = why[i]
                else:
                    why_i = ""
                if why_i:
                    org = (int(c_ * flow.tw * s) + 4, int((r_ + 1) * flow.th * s) - 6)
                    for col, th in (((0, 0, 0), 3), ((80, 80, 255), 1)):
                        cv2.putText(view, why_i, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, th, cv2.LINE_AA)
            H, W = view.shape[:2]
            arrow(view, (W / 2, H / 2), turn / args.down, (0, 230, 230), 12 * s, 3)

            px_s = turn * fps
            deg_s = np.degrees(px_s / (focal_1x * zoom))  # small-angle, at the screen centre
            agree = int((voting & ~red).sum())
            lines = [f"turn {turn[0]:+6.1f}, {turn[1]:+6.1f} px/frame   {px_s[0]:+7.0f}, {px_s[1]:+7.0f} px/s",
                     f"~{deg_s[0]:+6.1f}, {deg_s[1]:+6.1f} deg/s (zoom {zoom:g})   fps {fps:5.0f}",
                     f"tiles agreeing {agree}/{int(voting.sum())} voting, {int(static.sum())} static, "
                     f"of {len(conf)}   estimator {est_ms:.2f} ms"]
            for j, text in enumerate(lines):
                for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                    cv2.putText(view, text, (8, 20 + 18 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th, cv2.LINE_AA)

            # trace strip: turn px/frame, symmetric scale
            strip = np.zeros((120, W, 3), np.uint8)
            cv2.line(strip, (0, 60), (W, 60), (70, 70, 70), 1)
            tr = np.array(trace)
            lim = max(4.0, float(np.abs(tr).max()))
            xs = np.linspace(0, W - 1, len(tr)).astype(int)
            for axis, col in ((0, (0, 0, 230)), (1, (230, 120, 0))):
                ys = (60 - tr[:, axis] / lim * 55).astype(int)
                cv2.polylines(strip, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
            cv2.putText(strip, f"+/-{lim:.0f} px/frame  x red  y blue", (6, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, np.vstack([view, strip]))
            pinned = pinned or keep_above(WINDOW)
            if cv2.waitKey(1) in (27, ord("q")):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if reader is not None:
            reader.stop()
        if rec is not None:
            rec.close()
        camera.release()
        if window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

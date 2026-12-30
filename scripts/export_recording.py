"""Turn a session recorded with `aimbot.py --record` into an MP4 of its saved frames.

By default each frame gets the recorded diagnostics drawn on it:
  boxes        tracker rows: green = target class, cyan = crosshair class, track id above;
               the aimed-at track is yellow and thick
  crosshair    white cross where targeting took the crosshair to be (a crosshair-class row if
               any, else the capture centre)
  aim point    red cross at crosshair + raw deltas: where the bot aimed this frame (head offset,
               drop and lead included), only while it was aiming at something
  text         time, frame index, RMB/LMB/active, zoom; target distance, drop and lead; counts the
               bot queued this frame; user and bot mouse movement summed since the previous image

    python scripts/export_recording.py datasets/recordings/20261228_120000
    python scripts/export_recording.py SESSION --no-overlay --out clip.mp4 --fps 15 --scale 1.5
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def load_mouse(path):
    """(t_ns sorted, cumulative dx, cumulative dy) with a leading zero row, for interval sums."""
    t, dx, dy = [0], [0], [0]
    if path.exists():
        with open(path) as f:
            for row in csv.DictReader(f):
                t.append(int(row["t_ns"]))
                dx.append(int(row["dx"]))
                dy.append(int(row["dy"]))
    t, dx, dy = np.array(t), np.array(dx), np.array(dy)
    o = np.argsort(t, kind="stable")
    return t[o], np.cumsum(dx[o]), np.cumsum(dy[o])


def moved(mouse, t0, t1):
    t, cx, cy = mouse
    a, b = np.searchsorted(t, [t0, t1], side="right") - 1
    return int(cx[b] - cx[a]), int(cy[b] - cy[a])


def text(img, s, org, color=(255, 255, 255), scale=0.45):
    # dark box behind, not a thick black outline: in OpenCV 5 thickness also changes the glyph
    # advance, so an outline pass comes out wider than the text and doubles it
    (tw, th), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    x0, y0, x1, y1 = max(0, x - 2), max(0, y - th - 2), min(img.shape[1], x + tw + 2), min(img.shape[0], y + base + 1)
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] // 3
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def overlay(img, rec, meta, mouse_user, mouse_bot, t_prev):
    ts = meta["cfg"]["targeting_settings"]
    target_cls, cross_cls = ts["target_cls_id"], ts["crosshair_cls_id"]
    h, w = img.shape[:2]
    tracks = np.array(rec["tracks"], dtype=float).reshape(-1, 10)
    target = rec.get("target")
    target_id = target[0] if target else None

    centre = (w / 2, h / 2)
    cross_rows = tracks[tracks[:, 6] == cross_cls]
    if len(cross_rows):
        c = np.stack([(cross_rows[:, 0] + cross_rows[:, 2]) / 2, (cross_rows[:, 1] + cross_rows[:, 3]) / 2], 1)
        centre = tuple(c[np.argmin(np.abs(c - centre).sum(1))])

    for x1, y1, x2, y2, tid, score, cls, *_ in tracks:
        is_target = target_id is not None and tid == target_id and cls == target_cls
        color = (0, 230, 230) if is_target else (0, 200, 0) if cls == target_cls else (230, 200, 0) if cls == cross_cls else (150, 150, 150)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2 if is_target else 1)
        text(img, f"{int(tid)}", (int(x1), max(10, int(y1) - 3)), color, 0.4)

    cv2.drawMarker(img, (int(centre[0]), int(centre[1])), (255, 255, 255), cv2.MARKER_CROSS, 14, 1)
    raw = rec.get("raw", [0, 0])
    if target and (raw[0] or raw[1]):
        aim = (int(centre[0] + raw[0]), int(centre[1] + raw[1]))
        cv2.drawMarker(img, aim, (0, 0, 255), cv2.MARKER_CROSS, 14, 2)

    t_s = (rec["t_grab"] - meta["start_ns"]) / 1e9
    flags = " ".join(n for n, on in (("RMB", rec.get("rmb")), ("LMB", rec.get("lmb")), ("ACTIVE", rec.get("active"))) if on)
    lines = [f"t {t_s:7.2f}s  frame {rec['i']}  zoom {rec.get('zoom', 1):.2f}  {flags}"]
    if target:
        _, dist, drop, lx, ly = target
        parts = [f"target {int(target_id)}"]
        if dist is not None:
            parts.append(f"dist {dist:.0f}")
        if drop is not None:
            parts.append(f"drop {drop:.1f}px")
        if lx is not None:
            parts.append(f"lead {lx:+.1f},{ly:+.1f}px")
        lines.append("  ".join(parts))
    sent = rec.get("sent", [0, 0])
    ux, uy = moved(mouse_user, t_prev, rec["t_grab"])
    bx, by = moved(mouse_bot, t_prev, rec["t_grab"])
    lines.append(f"queued {sent[0]:+d},{sent[1]:+d}   since last image: user {ux:+d},{uy:+d}  bot {bx:+d},{by:+d}")
    for j, s in enumerate(lines):
        text(img, s, (6, 16 + 16 * j))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("session", type=Path)
    p.add_argument("--out", type=Path, help="default: <session>/recording.mp4")
    p.add_argument("--fps", type=float, help="video frame rate (default: the recording's image_fps)")
    p.add_argument("--no-overlay", action="store_true", help="plain frames, no diagnostics drawn")
    p.add_argument("--scale", type=float, default=1.0)
    args = p.parse_args()

    meta = json.loads((args.session / "meta.json").read_text())
    images = sorted((args.session / "frames").glob("*.png"))
    if not images:
        sys.exit(f"no frames in {args.session / 'frames'} (recorded with --record-fps 0?)")
    records = {}
    with open(args.session / "frames.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            records[rec["i"]] = rec
    mouse_user = load_mouse(args.session / "user_mouse.csv")
    mouse_bot = load_mouse(args.session / "bot_mouse.csv")

    fps = args.fps or meta.get("image_fps") or 15.0
    first = cv2.imread(str(images[0]))
    h, w = first.shape[:2]
    size = (int(w * args.scale), int(h * args.scale))
    out = args.out or args.session / "recording.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    t_prev = meta["start_ns"]
    missing = 0
    for path in images:
        img = cv2.imread(str(path))
        rec = records.get(int(path.stem))
        if rec is None:
            missing += 1
        elif not args.no_overlay:
            overlay(img, rec, meta, mouse_user, mouse_bot, t_prev)
        if rec is not None:
            t_prev = rec["t_grab"]
        if args.scale != 1.0:
            img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
        writer.write(img)
    writer.release()
    dur = len(images) / fps
    print(f"{out}: {len(images)} frames, {dur:.1f} s at {fps:g} fps"
          + (f" ({missing} frames had no record, drawn without overlay)" if missing else ""))


if __name__ == "__main__":
    main()

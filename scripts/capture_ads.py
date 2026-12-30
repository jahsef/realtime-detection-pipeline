"""Save screenshots of the centre capture region while aiming down sights (RMB held), for labelling.

Uses the bot's own capture (kwingrab on Linux, betterercam on Windows, same region as the
engine sees) and its RMB check. Frames land in datasets/ads_captures/<timestamp>/ as PNGs
(datasets/ is gitignored). Only new screen content is saved, at most --fps per second.
Ctrl+C to stop.

With --crosshair, each frame also runs the crosshair detector cfg.json's hsv_settings describe
(kernel, voting scheme, center crop; hsv_settings.enabled is ignored) and is saved with the
detection drawn on it: a cyan box and cross at the found crosshair.

    python scripts/capture_ads.py                 # plain 640x640 screenshots at 2 fps
    python scripts/capture_ads.py --crosshair     # crosshair drawn on each image
    python scripts/capture_ads.py --fps 4 --size 640 640 --out datasets/my_run
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cupy as cp
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aimbot import bootstrap  # noqa: E402
from src.aimbot.engine.detection_pipeline import build_crosshair_detector  # noqa: E402
from src.aimbot.input.inputdetector import InputDetector  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fps", type=float, default=2.0, help="max saves per second while ADS")
    p.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), default=(640, 640),
                   help="capture region at screen centre")
    p.add_argument("--out", type=Path, help="output folder (default datasets/ads_captures/<timestamp>)")
    p.add_argument("--crosshair", action="store_true", help="draw the detected crosshair on each saved image")
    args = p.parse_args()

    cfg = json.loads((ROOT / "config" / "cfg.json").read_text())
    out = args.out or ROOT / "datasets" / "ads_captures" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    camera = bootstrap.create_camera(bootstrap.get_screen_dims(cfg), tuple(args.size))
    rmb = InputDetector()  # RMB is polled on read; no listener thread needed
    period = 1.0 / args.fps

    detector = None
    if args.crosshair:
        hsv = cfg["targeting_settings"]["hsv_settings"]
        detector = build_crosshair_detector(cfg, tuple(args.size))
        print(f"crosshair: {hsv['crosshair_kernel']} / {hsv['voting_scheme']}, crop {hsv['center_crop']}")

    print(f"saving to {out} while RMB is held, Ctrl+C to stop")
    saved, found, last_save, fresh = 0, 0, 0.0, None
    try:
        while True:
            frame = camera.grab()
            if frame is not None:
                fresh = frame  # newest unsaved frame; None again once written
            now = time.perf_counter()
            if fresh is not None and rmb.is_rmb_pressed and now - last_save >= period:
                rgb = fresh.get() if hasattr(fresh, "get") else fresh
                saved += 1
                name = f"{saved:05d}.png"
                bgr = np.ascontiguousarray(rgb[..., ::-1])
                status = ""
                if detector is not None:
                    row = detector.detect(cp.asarray(rgb))
                    if len(row):
                        x1, y1, x2, y2 = (int(round(float(v))) for v in row[0, :4])
                        cv2.rectangle(bgr, (x1, y1), (x2, y2), (255, 255, 0), 1)
                        cv2.drawMarker(bgr, ((x1 + x2) // 2, (y1 + y2) // 2), (255, 255, 0), cv2.MARKER_CROSS, 12, 1)
                        found += 1
                    status = f", crosshair found in {found}"
                cv2.imwrite(str(out / name), bgr)
                print(f"\r{saved} saved{status}", end="", flush=True)
                last_save, fresh = now, None
            time.sleep(0.005)
    except KeyboardInterrupt:
        print(f"\n{saved} frames in {out}")
    finally:
        camera.release()


if __name__ == "__main__":
    main()

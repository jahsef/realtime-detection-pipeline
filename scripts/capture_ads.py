"""Save screenshots of the centre capture region while aiming down sights (RMB held), for labelling.

Uses the bot's own capture (kwingrab on Linux, betterercam on Windows, same region as the
engine sees) and its RMB check. Frames land in datasets/ads_captures/<timestamp>/ as PNGs
(datasets/ is gitignored). Only new screen content is saved, at most --fps per second.
Ctrl+C to stop.

    python scripts/capture_ads.py                 # 640x640 at 2 fps
    python scripts/capture_ads.py --fps 4 --size 640 640 --out datasets/my_run
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aimbot import bootstrap  # noqa: E402
from src.aimbot.input.inputdetector import InputDetector  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fps", type=float, default=2.0, help="max saves per second while ADS")
    p.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), default=(640, 640),
                   help="capture region at screen centre")
    p.add_argument("--out", type=Path, help="output folder (default datasets/ads_captures/<timestamp>)")
    args = p.parse_args()

    cfg = json.loads((ROOT / "config" / "cfg.json").read_text())
    out = args.out or ROOT / "datasets" / "ads_captures" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    camera = bootstrap.create_camera(bootstrap.get_screen_dims(cfg), tuple(args.size))
    rmb = InputDetector()  # RMB is polled on read; no listener thread needed
    period = 1.0 / args.fps

    print(f"saving to {out} while RMB is held, Ctrl+C to stop")
    saved, last_save, fresh = 0, 0.0, None
    try:
        while True:
            frame = camera.grab()
            if frame is not None:
                fresh = frame  # newest unsaved frame; None again once written
            now = time.perf_counter()
            if fresh is not None and rmb.is_rmb_pressed and now - last_save >= period:
                rgb = fresh.get() if hasattr(fresh, "get") else fresh
                saved += 1
                cv2.imwrite(str(out / f"{saved:05d}.png"), rgb[..., ::-1])
                print(f"\r{saved} saved", end="", flush=True)
                last_save, fresh = now, None
            time.sleep(0.005)
    except KeyboardInterrupt:
        print(f"\n{saved} frames in {out}")
    finally:
        camera.release()


if __name__ == "__main__":
    main()

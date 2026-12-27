"""Live aim diagnostic: the bot's capture -> detect -> track -> target-selector path with no mouse
output and no windows. While RMB is held it prints, per frame, what get_deltas works out for the
selected target: box height, distance, head offset and drop in px, aim point and deltas.

Run it instead of the bot (both would open a screen-share session), aim at someone, Ctrl+C to stop.

    python scripts/diag_aim.py [--every 5]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from ultralytics.utils.ops import xyxy2xywh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aimbot import bootstrap  # noqa: E402
from src.aimbot.data_parsing.targetselector import TargetSelector  # noqa: E402
from src.aimbot.engine.detection_pipeline import DetectionPipeline  # noqa: E402
from src.aimbot.input.inputdetector import InputDetector  # noqa: E402
from src.aimbot.utils import fpstracker  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--every", type=int, default=5, help="print every Nth frame while RMB is held")
    args = p.parse_args()

    cfg = json.loads((ROOT / "config" / "cfg.json").read_text())
    ts_cfg = cfg["targeting_settings"]
    print("cfg:", {k: ts_cfg[k] for k in ("head_toggle", "base_head_offset", "predict_drop", "lead_target",
                                          "zoom", "projectile_velocity", "min_frames_to_target")})
    screen_x, screen_y = bootstrap.get_screen_dims(cfg)
    pipeline = DetectionPipeline(cfg)
    hw = pipeline.base_hw_capture
    camera = bootstrap.create_camera((screen_x, screen_y), hw)
    fps = fpstracker.FPSTracker()
    ts = TargetSelector(cfg=cfg, detection_window_dim=hw, screen_hw=(screen_y, screen_x), fps_tracker=fps)
    tracker = bootstrap.create_tracker(cfg, pipeline.base_model.model_ext)
    rmb = InputDetector()
    print(f"screen {screen_x}x{screen_y}, capture {hw}, crosshair default {ts.detection_window_center}")
    print("hold RMB on a target; Ctrl+C to stop")

    n = 0
    try:
        while True:
            frame = pipeline.grab(camera)
            if frame is None:
                time.sleep(0.001)
                continue
            fps.update()
            results, bypass = pipeline.run(frame)
            results[:, 0:4] = xyxy2xywh(results[:, 0:4])
            tracker.update(results)
            tracker.multi_predict(tracks=None)
            tracked = tracker.get_active_tracks_with_lifetime()
            ts.refresh_target_memory(tracked)
            if not rmb.is_rmb_pressed:
                ts.reset_zoom()
                continue
            ts.update_zoom_interpolation()
            n += 1
            if not len(tracked) or n % args.every:
                if len(tracked):
                    ts.get_deltas(tracked)  # keep per-track distance history and LRU advancing
                continue

            sel = ts._select_enemy(tracked, ts_cfg["prioritize_oldest"])
            if sel is None:
                print("no enemy rows")
                continue
            det, crosshair = sel
            x1, y1, x2, y2 = det[:4]
            h = y2 - y1
            head_px = h * ts.base_head_offset if ts.head_toggle else 0.0
            dist = ts._calculate_distance(det)
            tof = ts._calculate_travel_time(dist)
            drop_px = ts._convert_to_screen_drop(ts._calculate_bullet_drop(tof), dist)
            deltas = ts.get_deltas(tracked)  # note: advances distance history a second time this frame
            print(f"id {int(det[4])} box h {h:5.1f} w {x2 - x1:5.1f}  zoom {ts.zoom:.2f}  dist {dist:6.1f}  "
                  f"head {head_px:5.1f}px  drop {drop_px:5.1f}px  centre ({(x1 + x2) / 2:.0f},{(y1 + y2) / 2:.0f})  "
                  f"aim y {(y1 + y2) / 2 - head_px - drop_px:.0f}  crosshair ({crosshair[0]:.0f},{crosshair[1]:.0f})  "
                  f"deltas {deltas}")
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()


if __name__ == "__main__":
    main()

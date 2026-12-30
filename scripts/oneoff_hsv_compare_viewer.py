"""ONE-OFF: delete this file once the fitted red_dot thresholds have been checked (docs/crosshair_hsv.md).

One always-on-top window over the live capture (or --video), panels left to right:
  frame
  previous red_dot   the first fit (hue 172 +/- 10, S 150..225, V 160..224)
  current red_dot    the default thresholds in hsv_crosshair.py (refit with the second sample batch,
                     hue 0 +/- 1, S 150..214, V 160..234); pixels it adds over previous are green,
                     pixels it drops are magenta

    python scripts/oneoff_hsv_compare_viewer.py [--video clip.mp4] [--scale 2]
"""
# DELETE LATER: one-off check of the fitted red_dot thresholds, not a maintained tool.

import argparse
import json
import sys
from pathlib import Path

import cupy as cp
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aimbot import bootstrap  # noqa: E402
from src.aimbot.engine import hsv_crosshair as hx  # noqa: E402
from scripts._topmost import keep_above  # noqa: E402

# (color_center, color_range, s_min, v_min, s_max, v_max), cupy_red_mask's argument order
CURRENT = (172, 20, 150, 160, 225, 224)  # previous fit
FITTED = (hx._HSV_COLOR_CENTER, hx._HSV_COLOR_RANGE, hx._HSV_S_MIN, hx._HSV_V_MIN, hx._HSV_S_MAX, hx._HSV_V_MAX)
WINDOW = "previous vs current red_dot"
CAPTURE = (640, 640)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path)
    p.add_argument("--scale", type=float, default=1.0)
    args = p.parse_args()
    cfg = json.loads((ROOT / "config" / "cfg.json").read_text())
    crop = cfg["targeting_settings"]["hsv_settings"]["center_crop"] or CAPTURE
    h, w = CAPTURE
    y0, x0 = (h - crop[0]) // 2, (w - crop[1]) // 2

    if args.video:
        video = cv2.VideoCapture(str(args.video))

        def grab():
            ok, bgr = video.read()
            if not ok:
                video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return None
            vy, vx = (bgr.shape[0] - h) // 2, (bgr.shape[1] - w) // 2
            return cp.asarray(np.ascontiguousarray(bgr[vy:vy + h, vx:vx + w, ::-1]))
    else:
        grab = bootstrap.create_camera(bootstrap.get_screen_dims(cfg), CAPTURE).grab

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    pinned = False

    while True:
        frame = grab()
        if frame is None:
            if cv2.waitKey(1) in (27, ord("q")):
                break
            continue
        roi = frame[y0:y0 + crop[0], x0:x0 + crop[1]]
        current = cp.asnumpy(hx.cupy_red_mask(roi, *CURRENT))
        fitted = cp.asnumpy(hx.cupy_red_mask(roi, *FITTED))
        rgb = cp.asnumpy(roi)
        added, dropped = fitted & ~current, current & ~fitted

        cur_vis = rgb * current[..., None]
        fit_vis = rgb * fitted[..., None]
        fit_vis[added] = (0, 255, 0)
        fit_vis[dropped] = (255, 0, 255)
        panels = [rgb.copy(), cur_vis, fit_vis]
        labels = ["frame", f"previous: {int(current.sum())} px",
                  f"current: {int(fitted.sum())} px, +{int(added.sum())} green, -{int(dropped.sum())} magenta"]
        for panel, text in zip(panels, labels):
            for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(panel, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, thick, cv2.LINE_AA)
        view = np.ascontiguousarray(np.hstack(panels)[..., ::-1])
        if args.scale != 1.0:
            view = cv2.resize(view, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_NEAREST)
        cv2.imshow(WINDOW, view)
        pinned = pinned or keep_above(WINDOW)  # the window only exists once shown
        if cv2.waitKey(1 if args.video is None else 33) in (27, ord("q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

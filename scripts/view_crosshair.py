"""Live, always-on-top view of the crosshair detector the bot builds from config/cfg.json.

Shows the captured region, the detector's intermediate masks and its result:
  red_dot / tracer   raw HSV mask, then the scheme's own filtering (row-suppression for
                     heuristic_spam, the 2x2 erosion for tracer)
  scope              the vertical / horizontal line masks
  scope+red_dot      both of the above
HSV kernels get trackbars seeded from the detector's thresholds, which retune it live.
hsv_settings.enabled is ignored: the viewer always runs the configured kernel.

    python scripts/view_crosshair.py                       # whatever cfg.json says
    python scripts/view_crosshair.py --kernel scope --video clip.mp4
    python scripts/view_crosshair.py --kernel red_dot --scheme simple --crop 160 160
    python scripts/view_crosshair.py --set targeting_settings.crosshair_cls_id=3
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import cupy as cp
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aimbot import bootstrap  # noqa: E402
from src.aimbot.engine.detection_pipeline import build_crosshair_detector  # noqa: E402
from src.aimbot.engine.hsv_crosshair import HSVCrosshairDetector, cupy_red_mask, red_mask_suppress  # noqa: E402
from src.aimbot.engine.scope_crosshair import ScopeCrosshairDetector, ScopeRedDotDetector  # noqa: E402
from scripts._topmost import keep_above  # noqa: E402

WINDOW = "crosshair"
HSV_SETTINGS = ("targeting_settings", "hsv_settings")
TRACKBARS = (("center", 179), ("range", 180), ("s_min", 255), ("v_min", 255), ("s_max", 255), ("v_max", 255))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cfg", type=Path, default=ROOT / "config" / "cfg.json")
    p.add_argument("--kernel", help="hsv_settings.crosshair_kernel: red_dot, tracer, scope, scope+red_dot")
    p.add_argument("--scheme", help="hsv_settings.voting_scheme")
    p.add_argument("--crop", type=int, nargs=2, metavar=("H", "W"), help="hsv_settings.center_crop; 0 0 = whole frame")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="any cfg override, dotted path, JSON value (repeatable)")
    p.add_argument("--capture", type=int, nargs=2, metavar=("H", "W"), default=(640, 640),
                   help="capture region at screen centre; match the engine's input (default 640 640)")
    p.add_argument("--video", type=Path, help="play a recording (centre-cropped) instead of capturing")
    p.add_argument("--scale", type=float, default=1.0, help="display scale")
    return p.parse_args(argv)


def set_path(cfg: dict, dotted: str, value) -> None:
    *parents, leaf = dotted.split(".")
    node = cfg
    for k in parents:
        node = node.get(k) if isinstance(node, dict) else None
    if not isinstance(node, dict) or leaf not in node:
        raise SystemExit(f"--set {dotted}: no such cfg key")
    node[leaf] = value


def build_cfg(args) -> dict:
    cfg = copy.deepcopy(json.loads(args.cfg.read_text()))
    hsv = ".".join(HSV_SETTINGS)
    if args.kernel:
        set_path(cfg, f"{hsv}.crosshair_kernel", args.kernel)
    if args.scheme:
        set_path(cfg, f"{hsv}.voting_scheme", args.scheme)
    if args.crop:
        set_path(cfg, f"{hsv}.center_crop", list(args.crop) if all(args.crop) else None)
    for kv in args.set:
        key, _, raw = kv.partition("=")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw  # bare strings need no quotes
        set_path(cfg, key, value)
    return cfg


def frame_source(args, cfg):
    """() -> (H, W, 3) uint8 RGB cupy frame, or None when nothing new arrived."""
    h, w = args.capture
    if args.video:
        video = cv2.VideoCapture(str(args.video))

        def grab():
            ok, bgr = video.read()
            if not ok:
                video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return None
            y0, x0 = (bgr.shape[0] - h) // 2, (bgr.shape[1] - w) // 2
            return cp.asarray(np.ascontiguousarray(bgr[y0:y0 + h, x0:x0 + w, ::-1]))
        return grab
    camera = bootstrap.create_camera(bootstrap.get_screen_dims(cfg), (h, w))
    return camera.grab


def hsv_part(det) -> HSVCrosshairDetector | None:
    """The HSV detector whose thresholds the trackbars drive, if any."""
    if isinstance(det, HSVCrosshairDetector):
        return det
    if isinstance(det, ScopeRedDotDetector):
        return det.red
    return None


def paste(frame_hw, mask: np.ndarray, y0: int, x0: int) -> np.ndarray:
    full = np.zeros(frame_hw, dtype=bool)
    full[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] = mask
    return full


def mask_panels(det, frame: cp.ndarray, frame_np: np.ndarray):
    """[(title, RGB uint8 image)] of the detector's intermediate masks, at frame size."""
    hw = frame_np.shape[:2]
    out = []
    red = hsv_part(det)
    if red is not None:
        roi = red._crop(frame)
        c, r, s_min, v_min, s_max, v_max = red._hsv
        raw = cp.asnumpy(cupy_red_mask(roi, c, r, s_min, v_min, s_max, v_max))
        out.append((f"hsv mask ({int(raw.sum())} px)", frame_np * paste(hw, raw, red._y0, red._x0)[..., None]))
        if red.voting_scheme == "heuristic_spam":
            kept = cp.asnumpy(red_mask_suppress(roi, c, r, s_min, v_min, s_max, v_max))
            out.append((f"row-suppressed ({int(kept.sum())} px)", frame_np * paste(hw, kept, red._y0, red._x0)[..., None]))
        elif red.tracer_mode:
            kept = cp.asnumpy(red._red_mask(roi))
            out.append((f"eroded ({int(kept.sum())} px)", frame_np * paste(hw, kept, red._y0, red._x0)[..., None]))
    scope = det if isinstance(det, ScopeCrosshairDetector) else getattr(det, "scope", None)
    if scope is not None:
        _, (fx, fy) = scope.process_roi(scope._crop(frame))
        for title, m in ((f"vertical lines (col {fx:.2f})", scope.masks[0]),
                         (f"horizontal lines (row {fy:.2f})", scope.masks[1])):
            m = paste(hw, cp.asnumpy(m).astype(bool), scope._y0, scope._x0)
            out.append((title, np.repeat(m[..., None] * np.uint8(255), 3, axis=2)))
    return out


def rois(det):
    """(y0, x0, h, w) of every crop the detector reads."""
    red = hsv_part(det)
    scope = det if isinstance(det, ScopeCrosshairDetector) else getattr(det, "scope", None)
    out = []
    if red is not None:
        out.append((red._y0, red._x0, red.roi_h, red.roi_w))
    if scope is not None:
        out.append((scope._y0, scope._x0, scope.roi, scope.roi))
    return out


def result_panel(det, frame: cp.ndarray, frame_np: np.ndarray) -> np.ndarray:
    vis = frame_np.copy()
    for y0, x0, h, w in rois(det):
        cv2.rectangle(vis, (x0, y0), (x0 + w - 1, y0 + h - 1), (255, 255, 0), 1)
    row = det.detect(frame)
    if row.shape[0]:
        x1, y1, x2, y2 = row[0, :4]
        pt = (int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2)))
        cv2.drawMarker(vis, pt, (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=1)
        cv2.circle(vis, pt, 6, (0, 255, 0), 1)
    return vis


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = np.ascontiguousarray(img)
    for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, thick, cv2.LINE_AA)
    return img


def tile(panels):
    """Panels side by side, wrapping to a second row past 4."""
    cols = min(4, len(panels))
    blank = np.zeros_like(panels[0])
    rows = [panels[i:i + cols] for i in range(0, len(panels), cols)]
    rows[-1] = rows[-1] + [blank] * (cols - len(rows[-1]))
    return np.vstack([np.hstack(r) for r in rows])


def main(argv=None):
    args = parse_args(argv)
    cfg = build_cfg(args)
    hsv_cfg = cfg[HSV_SETTINGS[0]][HSV_SETTINGS[1]]
    det = build_crosshair_detector(cfg, tuple(args.capture))
    grab = frame_source(args, cfg)
    print(f"kernel={hsv_cfg['crosshair_kernel']} scheme={hsv_cfg['voting_scheme']} "
          f"crop={hsv_cfg['center_crop']} capture={tuple(args.capture)}")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    pinned = False
    red = hsv_part(det)
    if red is not None:
        for (name, mx), val in zip(TRACKBARS, red._hsv):
            cv2.createTrackbar(name, WINDOW, int(val), mx, lambda _: None)

    while True:
        frame = grab()
        if frame is None:
            if cv2.waitKey(1) in (27, ord("q")):
                break
            continue
        if red is not None:
            red._hsv = tuple(cv2.getTrackbarPos(name, WINDOW) for name, _ in TRACKBARS)
        frame_np = cp.asnumpy(frame)
        panels = [("frame", frame_np), *mask_panels(det, frame, frame_np),
                  ("result", result_panel(det, frame, frame_np))]
        view = tile([label(img, title) for title, img in panels])
        if args.scale != 1.0:
            view = cv2.resize(view, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        cv2.imshow(WINDOW, view[..., ::-1])
        pinned = pinned or keep_above(WINDOW)  # the window only exists once shown
        if cv2.waitKey(1 if args.video is None else 33) in (27, ord("q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

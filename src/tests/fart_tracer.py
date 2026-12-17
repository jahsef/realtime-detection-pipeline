import sys
import logging
from pathlib import Path

import betterercam
import cv2
import numpy as np
import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.aimbot.engine import hsv_crosshair as hx
from src.aimbot.engine.hsv_crosshair import HSVCrosshairDetector, cupy_red_mask
from src.aimbot.utils.utils import log

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s', force=True)
logging.getLogger('aimbot').setLevel(logging.DEBUG)
logging.getLogger('betterercam').setLevel(logging.INFO)

screen_size = (2560, 1440)
screen_center = (screen_size[0] // 2, screen_size[1] // 2)
capture_size = (320, 320)
center_crop = (
    screen_center[0] - capture_size[0] // 2,
    screen_center[1] - capture_size[1] // 2,
    screen_center[0] + capture_size[0] // 2,
    screen_center[1] + capture_size[1] // 2,
)
camera = betterercam.create(
    nvidia_gpu=True, max_buffer_len=2, region=center_crop, output_color="BGR"
)
N_PANELS = 4
cv2.namedWindow("screen", cv2.WINDOW_NORMAL)
cv2.resizeWindow("screen", capture_size[1] * N_PANELS, capture_size[0])
cv2.setWindowProperty("screen", cv2.WND_PROP_TOPMOST, 1)
combined_frame_buffer = np.ndarray(
    shape=(capture_size[0], capture_size[1] * N_PANELS, 3), dtype=np.uint8
)

detector = HSVCrosshairDetector("weighted_center", crosshair_cls_id=2,
                                frame_hw=(capture_size[1], capture_size[0]), kernel="tracer")

# defaults are the detector's own tracer constants; trackbars override them live on the detector
HSV_DEFAULTS = {"center": (hx._TRACER_HSV_COLOR_CENTER, 179), "range": (hx._TRACER_HSV_COLOR_RANGE, 180),
                "s_min": (hx._TRACER_HSV_S_MIN, 255), "s_max": (hx._TRACER_HSV_S_MAX, 255),
                "v_min": (hx._TRACER_HSV_V_MIN, 255), "v_max": (hx._TRACER_HSV_V_MAX, 255)}
for name, (val, mx) in HSV_DEFAULTS.items():
    cv2.createTrackbar(name, "screen", val, mx, lambda _: None)

LOG_EVERY = 144
frame_idx = -1

while True:
    frame_idx += 1
    should_log = (frame_idx % LOG_EVERY == 0)
    frame = camera.grab()
    if frame is None:
        continue

    hsv = {name: cv2.getTrackbarPos(name, "screen") for name in HSV_DEFAULTS}
    detector._hsv = (hsv["center"], hsv["range"], hsv["s_min"], hsv["v_min"], hsv["s_max"], hsv["v_max"])
    rgb = frame[..., ::-1]
    final_pt = detector._process(rgb)  # (cy, cx) in crop coords
    eroded = detector._erode_buf
    cp_mask = cupy_red_mask(rgb, color_center=hsv["center"], color_range=hsv["range"],
                            s_min=hsv["s_min"], s_max=hsv["s_max"], v_min=hsv["v_min"], v_max=hsv["v_max"])

    frame_np = cp.asnumpy(frame)
    mask_np = cp.asnumpy(cp_mask)[..., None]
    eroded_np = cp.asnumpy(eroded)[..., None]

    result_vis = frame_np.copy()
    if final_pt is not None:
        fy, fx = int(final_pt[0]), int(final_pt[1])
        cv2.drawMarker(result_vis, (fx, fy), (0, 255, 0),
                       markerType=cv2.MARKER_CROSS, markerSize=14, thickness=1)
        cv2.circle(result_vis, (fx, fy), 6, (0, 255, 0), 1)

    w = capture_size[1]
    combined_frame_buffer[:, :w] = frame_np
    combined_frame_buffer[:, w:2 * w] = frame_np * mask_np
    combined_frame_buffer[:, 2 * w:3 * w] = frame_np * eroded_np
    combined_frame_buffer[:, 3 * w:4 * w] = result_vis

    n_px = int(mask_np.sum())
    n_eroded = int(eroded_np.sum())
    for text, x_off in [("OG image", 0), (f"tracer mask ({n_px} px)", w), (f"eroded ({n_eroded} px)", 2 * w),
                        ("weighted_center result", 3 * w)]:
        org = (x_off + 10, 26)
        cv2.putText(combined_frame_buffer, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(combined_frame_buffer, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    if should_log:
        if final_pt is not None:
            log(f"frame={frame_idx} final=({final_pt[0]:.2f},{final_pt[1]:.2f}) mask_px={n_px} eroded_px={n_eroded} hsv={hsv}", "DEBUG")
        else:
            log(f"frame={frame_idx} no detection (empty mask)", "DEBUG")

    cv2.imshow("screen", combined_frame_buffer)
    cv2.waitKey(1)

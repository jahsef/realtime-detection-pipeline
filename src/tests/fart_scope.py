import sys
import logging
from pathlib import Path

import cv2
import numpy as np
import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.aimbot.engine.scope_crosshair import ScopeCrosshairDetector
from src.aimbot.utils.utils import log

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s', force=True)
logging.getLogger('aimbot').setLevel(logging.DEBUG)
logging.getLogger('betterercam').setLevel(logging.INFO)

screen_size = (2560, 1440)
screen_center = (screen_size[0] // 2, screen_size[1] // 2)
capture_size = (400, 400)
center_crop = (
    screen_center[0] - capture_size[0] // 2,
    screen_center[1] - capture_size[1] // 2,
    screen_center[0] + capture_size[0] // 2,
    screen_center[1] + capture_size[1] // 2,
)

# optional: pass a recording to play it back instead of live capture
video = cv2.VideoCapture(sys.argv[1]) if len(sys.argv) > 1 else None
if video is None:
    import betterercam
    camera = betterercam.create(
        nvidia_gpu=True, max_buffer_len=2, region=center_crop, output_color="BGR"
    )


def grab():
    if video is None:
        return camera.grab()
    ok, frame = video.read()
    if not ok:
        video.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return None
    x0, y0, x1, y1 = center_crop
    return cp.asarray(np.ascontiguousarray(frame[y0:y1, x0:x1]))


detector = ScopeCrosshairDetector(crosshair_cls_id=2, frame_hw=(capture_size[1], capture_size[0]))


N_PANELS = 4
cv2.namedWindow("screen", cv2.WINDOW_NORMAL)
cv2.resizeWindow("screen", capture_size[1] * N_PANELS, capture_size[0])
cv2.setWindowProperty("screen", cv2.WND_PROP_TOPMOST, 1)
combined_frame_buffer = np.ndarray(
    shape=(capture_size[0], capture_size[1] * N_PANELS, 3), dtype=np.uint8
)

LOG_EVERY = 144
frame_idx = -1

while True:
    frame_idx += 1
    should_log = (frame_idx % LOG_EVERY == 0)
    frame = grab()
    if frame is None:
        continue

    pt, (fx, fy) = detector.process_roi(frame[..., ::-1])
    vert, horz = (cp.asnumpy(m) for m in detector.masks)
    frame_np = cp.asnumpy(frame)

    result_vis = frame_np.copy()
    if pt is not None:
        px, py = int(round(pt[0])), int(round(pt[1]))
        cv2.drawMarker(result_vis, (px, py), (0, 255, 0),
                       markerType=cv2.MARKER_CROSS, markerSize=14, thickness=1)
        cv2.circle(result_vis, (px, py), 6, (0, 255, 0), 1)

    w = capture_size[1]
    combined_frame_buffer[:, :w] = frame_np
    combined_frame_buffer[:, w:2 * w] = cv2.cvtColor(vert * 255, cv2.COLOR_GRAY2BGR)
    combined_frame_buffer[:, 2 * w:3 * w] = cv2.cvtColor(horz * 255, cv2.COLOR_GRAY2BGR)
    combined_frame_buffer[:, 3 * w:4 * w] = result_vis

    for text, x_off in [("OG image", 0), (f"vertical lines (col {fx:.2f})", w),
                        (f"horizontal lines (row {fy:.2f})", 2 * w), ("cross result", 3 * w)]:
        org = (x_off + 10, 26)
        cv2.putText(combined_frame_buffer, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(combined_frame_buffer, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    if should_log:
        if pt is not None:
            log(f"frame={frame_idx} cross=({pt[0]:.2f},{pt[1]:.2f}) frac=({fx:.2f},{fy:.2f})", "DEBUG")
        else:
            log(f"frame={frame_idx} no cross frac=({fx:.2f},{fy:.2f})", "DEBUG")

    cv2.imshow("screen", combined_frame_buffer)
    cv2.waitKey(1 if video is None else 33)

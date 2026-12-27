"""ONE-OFF: delete this file once the blob-shape filter has been judged (kept or folded into the kernel).

One always-on-top window over the live capture (or --video, or --images DIR), panels left to right:
  frame            the center crop, with the original detector's point (cyan) and the new one's (yellow)
  original         the red_dot HSV mask as heuristic_spam sees it; cyan cross = its centroid
  blob shape       the same mask (optionally after a 3x3 opening) split into connected blobs: green = kept,
                   red = rejected as oblong, orange = rejected as hollow / sparse, grey = too small;
                   yellow cross = centroid of the largest kept blob

Blob test, from each blob's pixel count n and coordinate covariance (eigenvalues l1 >= l2):
  roundness = l2 / l1                 ~1 for a circle, small for anything oblong at any angle or size
  fill      = n / (4 pi sqrt(l1 l2))  ~1 for a filled disc or ellipse, ~0.3 for a ring (the
                                       hollow tracer halo), low for sparse speckle
  solid     = n / (n + hole pixels)   only for blobs passing the above: catches small thick rings,
                                       whose moments still look disc-like (fill ~0.7)
Plain cupy (label + bincount) plus a host-side hole fill on the few survivors, not tuned for speed.

    python scripts/oneoff_blob_shape_viewer.py [--images datasets/crosshair_hsv] [--video clip.mp4]
        [--min-round 0.5] [--min-fill 0.7] [--min-solid 0.9] [--min-area 3] [--opening] [--scale 2]
"""
# DELETE LATER: one-off comparison of the heuristic_spam kernel vs a blob-shape filter.

import argparse
import json
import sys
from pathlib import Path

import cupy as cp
import cv2
import numpy as np
import scipy.ndimage as sndi
from cupyx.scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aimbot import bootstrap  # noqa: E402
from src.aimbot.engine import hsv_crosshair as hx  # noqa: E402
from scripts._topmost import keep_above  # noqa: E402

CAPTURE = (640, 640)
WINDOW = "original vs blob shape"
HSV = dict(color_center=hx._HSV_COLOR_CENTER, color_range=hx._HSV_COLOR_RANGE, s_min=hx._HSV_S_MIN,
           v_min=hx._HSV_V_MIN, s_max=hx._HSV_S_MAX, v_max=hx._HSV_V_MAX)
EIGHT = cp.ones((3, 3), dtype=bool)


def blob_filter(mask, min_round, min_fill, min_area, min_solid=0.9, opening=False):
    """(centroid (cy, cx) or None, labels, per-label status: 0 bg, 1 kept, 2 oblong, 3 hollow, 4 small)."""
    # the real dot is only 4-12 px (2x2 .. 4x3), so a 3x3 opening erases it; off by default
    opened = ndimage.binary_opening(mask, structure=EIGHT) if opening else mask
    labels, n = ndimage.label(opened, structure=EIGHT)
    status = cp.zeros(n + 1, dtype=cp.int32)
    if n == 0:
        return None, labels, status
    ys, xs = cp.nonzero(labels)
    lab = labels[ys, xs]
    ys, xs = ys.astype(cp.float64), xs.astype(cp.float64)
    cnt = cp.bincount(lab, minlength=n + 1).astype(cp.float64)
    c = cp.maximum(cnt, 1)
    my, mx = cp.bincount(lab, ys, n + 1) / c, cp.bincount(lab, xs, n + 1) / c
    # covariance with the 1/12 a unit pixel adds per axis, so tiny blobs aren't degenerate
    vyy = cp.bincount(lab, ys * ys, n + 1) / c - my * my + 1 / 12
    vxx = cp.bincount(lab, xs * xs, n + 1) / c - mx * mx + 1 / 12
    vxy = cp.bincount(lab, ys * xs, n + 1) / c - my * mx
    tr, det = vyy + vxx, cp.maximum(vyy * vxx - vxy * vxy, 1e-12)
    disc = cp.sqrt(cp.maximum(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + disc, cp.maximum(tr / 2 - disc, 1e-12)
    roundness = l2 / l1
    fill = cnt / (4 * cp.pi * cp.sqrt(det))
    status = cp.where(cnt < min_area, 4, cp.where(roundness < min_round, 2, cp.where(fill < min_fill, 3, 1)))
    status[0] = 0
    survivors = cp.asnumpy(cp.nonzero(status == 1)[0])
    if len(survivors):
        lab_h = cp.asnumpy(labels)
        boxes = sndi.find_objects(lab_h)
        for k in survivors:
            blob = lab_h[boxes[k - 1]] == k
            holes = int(sndi.binary_fill_holes(blob).sum()) - int(blob.sum())
            if blob.sum() / (blob.sum() + holes) < min_solid:
                status[k] = 3
    kept = cp.where(status == 1, cnt, 0)
    best = int(cp.argmax(kept))
    if kept[best] <= 0:
        return None, labels, status
    return (float(my[best]), float(mx[best])), labels, status


def draw_cross(img, pt, color):
    if pt is not None:
        cv2.drawMarker(img, (int(round(pt[1])), int(round(pt[0]))), color, cv2.MARKER_CROSS, 14, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--video", type=Path)
    p.add_argument("--images", type=Path, help="folder of 640x640 PNGs (e.g. from capture_ads.py); n/p to step")
    p.add_argument("--min-round", type=float, default=0.5)
    p.add_argument("--min-fill", type=float, default=0.7)
    p.add_argument("--min-solid", type=float, default=0.9)
    p.add_argument("--min-area", type=int, default=3)
    p.add_argument("--opening", action="store_true", help="3x3 opening before labelling (erases dots under 3x3)")
    p.add_argument("--scale", type=float, default=1.0)
    args = p.parse_args()
    cfg = json.loads((ROOT / "config" / "cfg.json").read_text())
    crop = cfg["targeting_settings"]["hsv_settings"]["center_crop"] or CAPTURE
    h, w = CAPTURE
    y0, x0 = (h - crop[0]) // 2, (w - crop[1]) // 2
    orig = hx.HSVCrosshairDetector("heuristic_spam", 0, CAPTURE, tuple(crop))

    images, idx = None, 0
    if args.images:
        images = sorted(args.images.glob("*.png"))

        def grab():
            bgr = cv2.imread(str(images[idx]))
            return cp.asarray(np.ascontiguousarray(bgr[..., ::-1]))
    elif args.video:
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
    palette = np.array([[0, 0, 0], [0, 255, 0], [255, 0, 0], [255, 140, 0], [110, 110, 110]], np.uint8)
    while True:
        frame = grab()
        if frame is None:
            if cv2.waitKey(1) in (27, ord("q")):
                break
            continue
        roi = frame[y0:y0 + crop[0], x0:x0 + crop[1]]
        mask = hx.cupy_red_mask(roi, **HSV)

        row = orig.detect(frame)
        o_pt = None if not len(row) else ((row[0, 1] + row[0, 3]) / 2 - y0, (row[0, 0] + row[0, 2]) / 2 - x0)
        n_pt, labels, status = blob_filter(mask, args.min_round, args.min_fill, args.min_area, args.min_solid, args.opening)

        rgb = cp.asnumpy(roi)
        panel_o = rgb * cp.asnumpy(mask)[..., None]
        panel_n = palette[cp.asnumpy(status[labels])]
        panel_f = rgb.copy()
        for img in (panel_f, panel_o):
            draw_cross(img, o_pt, (0, 255, 255))
        for img in (panel_f, panel_n):
            draw_cross(img, n_pt, (255, 255, 0))
        st = cp.asnumpy(status[1:])
        labels_txt = ["frame" + (f" {images[idx].name}" if images else ""),
                      f"original: {int(mask.sum())} px",
                      f"kept {int((st == 1).sum())}  oblong {int((st == 2).sum())}  hollow {int((st == 3).sum())}"]
        for img, text in zip((panel_f, panel_o, panel_n), labels_txt):
            for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, thick, cv2.LINE_AA)
        view = np.ascontiguousarray(np.hstack([panel_f, panel_o, panel_n])[..., ::-1])
        if args.scale != 1.0:
            view = cv2.resize(view, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_NEAREST)
        cv2.imshow(WINDOW, view)
        pinned = pinned or keep_above(WINDOW)
        key = cv2.waitKey(0 if images else (1 if args.video is None else 33))
        if key in (27, ord("q")):
            break
        if images:
            idx = (idx + (-1 if key == ord("p") else 1)) % len(images)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "scope_hsv_template_shenanigans"

CROP = 400
# thin reticles are a ~1px dark core with ~3px antialiased falloff; thick-bar reticles are ~16px wide at CROP
KS = (4, 12)
CONTRAST = 25
DARK_MAX = 130
# small scopes with a center gap only reach ~0.28-0.47 coverage, so the arm check below carries the FP rejection
MIN_FRAC = 0.25
# down/left/right arms out from the intersection need this much line (fraction of CROP); top is optional for T scopes
MIN_ARM = 0.05
# labeled reticles sit within ~85px of center; T-shaped scene edges further out are rejected
MAX_OFFSET = 0.3
# line pixels must sit in a straight run at least this long; drops short edges and ticks, keeps long thin lines
MIN_RUN = 12


def line_masks(gray):
    g = gray.astype(np.int16)
    h, w = g.shape
    dark = g < DARK_MAX
    vert = np.zeros_like(dark)
    horz = np.zeros_like(dark)
    for k in KS:
        p = np.pad(g, k, mode="edge")
        left, right = p[k:k + h, :w], p[k:k + h, 2 * k:]
        up, down = p[:h, k:k + w], p[2 * k:, k:k + w]
        vert |= dark & (np.minimum(left, right) - g > CONTRAST)
        horz |= dark & (np.minimum(up, down) - g > CONTRAST)
    vert = cv2.morphologyEx(vert.view(np.uint8), cv2.MORPH_OPEN, np.ones((MIN_RUN, 1), np.uint8)).view(bool)
    horz = cv2.morphologyEx(horz.view(np.uint8), cv2.MORPH_OPEN, np.ones((1, MIN_RUN), np.uint8)).view(bool)
    return vert, horz


def _center_prior(n):
    x = np.arange(n) - (n - 1) / 2
    sigma = (n / 2) / 1.665
    return np.exp(-x ** 2 / (2 * sigma ** 2))


# center prior breaks ties against stadia bars and scene poles; the reticle sits near screen center
def _peak(counts):
    i = int(np.argmax(counts * _center_prior(len(counts))))
    lo, hi = max(0, i - 2), min(len(counts), i + 3)
    c = counts[lo:hi].astype(np.float64)
    if c.sum() == 0:
        return float(i), 0
    return float((c * np.arange(lo, hi)).sum() / c.sum()), counts[i]


def detect(bgr, min_frac=MIN_FRAC):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    vert, horz = line_masks(gray)
    h, w = gray.shape
    cx, vcount = _peak(vert.sum(axis=0))
    cy, hcount = _peak(horz.sum(axis=1))
    fx, fy = vcount / h, hcount / w
    xi, yi = int(round(cx)), int(round(cy))
    col = vert[:, max(0, xi - 2):xi + 3].any(axis=1)
    row = horz[max(0, yi - 2):yi + 3, :].any(axis=0)
    arms_ok = min(col[yi:].sum() / h, row[:xi].sum() / w, row[xi:].sum() / w) >= MIN_ARM
    centered = max(abs(cx - (w - 1) / 2) / w, abs(cy - (h - 1) / 2) / h) <= MAX_OFFSET
    found = fx >= min_frac and fy >= min_frac and arms_ok and centered
    return (cx, cy) if found else None, (fx, fy), (vert, horz)



def center_crop(img, size=CROP):
    h, w = img.shape[:2]
    y0, x0 = (h - size) // 2, (w - size) // 2
    return img[y0:y0 + size, x0:x0 + size]


def load_labels():
    with open(DATA / "labels.csv", newline="") as fh:
        return {row["frame"]: (row["label"], "") for row in csv.DictReader(fh)}


def evaluate():
    labels = load_labels()
    print(Counter(l for l, _ in labels.values()))
    table = Counter()
    rows = []
    for name, (label, note) in sorted(labels.items()):
        pt, (fx, fy), _ = detect(center_crop(cv2.imread(str(DATA / "frames" / name))))
        table[(label, pt is not None)] += 1
        rows.append((name, label, pt, fx, fy, note))
    for (label, found), n in sorted(table.items()):
        print(f"{label:14s} detected={found!s:5s} {n}")
    print("\nmismatches:")
    for name, label, pt, fx, fy, note in rows:
        if (label == "cross") != (pt is not None):
            print(f"  {name} {label:13s} pt={pt} frac=({fx:.2f},{fy:.2f}) {note}")
    cross_pts = np.array([r[2] for r in rows if r[1] == "cross" and r[2] is not None])
    if len(cross_pts):
        off = cross_pts - (CROP - 1) / 2
        print(f"\ncross offset from crop center: mean {off.mean(0).round(1)}, max abs {np.abs(off).max(0).round(1)}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
        print(detect(img)[:2])
    else:
        evaluate()

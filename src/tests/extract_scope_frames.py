import sys
from pathlib import Path

import cv2

STEP = 30
CROP = 640


def main(video, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    idx = saved = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % STEP == 0:
            _, frame = cap.retrieve()
            h, w = frame.shape[:2]
            y0, x0 = (h - CROP) // 2, (w - CROP) // 2
            cv2.imwrite(str(out_dir / f"f{idx:05d}.png"), frame[y0:y0 + CROP, x0:x0 + CROP])
            saved += 1
        idx += 1
    print(f"saved {saved} crops from {idx} frames to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

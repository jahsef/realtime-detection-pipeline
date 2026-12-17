import ctypes
import time
from ctypes import wintypes

import cv2
import numpy as np

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

# without this, cursor coords are scaled on high-DPI displays and miss the real pixel
ctypes.windll.shcore.SetProcessDpiAwareness(2)

gdi32.GetPixel.restype = wintypes.DWORD
POLL_HZ = 30


def read_pixel(hdc, x, y):
    c = gdi32.GetPixel(hdc, x, y)
    return c & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF


def main():
    hdc = user32.GetDC(0)
    pt = wintypes.POINT()
    try:
        while True:
            user32.GetCursorPos(ctypes.byref(pt))
            r, g, b = read_pixel(hdc, pt.x, pt.y)
            h, s, v = cv2.cvtColor(np.array([[[b, g, r]]], dtype=np.uint8), cv2.COLOR_BGR2HSV)[0, 0]
            print(f"\r({pt.x:5d},{pt.y:5d})  BGR=({b:3d},{g:3d},{r:3d})  HSV=({h:3d},{s:3d},{v:3d})   ", end="", flush=True)
            time.sleep(1 / POLL_HZ)
    except KeyboardInterrupt:
        print()
    finally:
        user32.ReleaseDC(0, hdc)


if __name__ == "__main__":
    main()

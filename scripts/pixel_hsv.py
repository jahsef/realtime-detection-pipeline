"""Live HSV (OpenCV scale: H 0..179, S/V 0..255, as the crosshair kernels use) of the pixel under the cursor.

Windows: printed in the console from GetCursorPos + GetPixel.
Linux (KDE Wayland): a magnifier follows the cursor: the pixels around the cursor's hotspot
zoomed, the sampled one boxed, and its HSV / RGB. Wayland gives apps neither the cursor position
nor the screen (nor a way to change the cursor outside their own windows), so:
  - cursor: a tiny KWin script, loaded for the run and unloaded after, streams workspace.cursorPos
    to this process over DBus
  - pixels: kwingrab captures the whole monitor (same share permission as the bot, so no prompt)
  - label: an override-redirect Tk window, which XWayland lets position itself
Nothing grabs input, so keep using the desktop normally. Ctrl+C in the terminal to stop.
    --append FILE   (Linux) each Space press in the terminal appends the current "h,s,v" line,
                    the data/*tracer_hsv.txt format
"""

import argparse
import base64
import os
import select
import signal
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

SCRIPT_NAME = "rdp_pixel_hsv"
BUS_NAME = "org.rdp.PixelHsv"
OFFSET = 24  # magnifier distance from the cursor; more than RADIUS, so it never captures itself
RADIUS = 7   # magnified patch is (2 * RADIUS + 1) px square
ZOOM = 9     # screen px -> magnifier px

# pushes the cursor position to BUS_NAME on every move (cursorPosChanged), polling as a fallback
_KWIN_JS = """
let last = null;
function send() {
    const p = workspace.cursorPos;
    const k = p.x + "," + p.y;
    if (k === last) return;
    last = k;
    callDBus("%(bus)s", "/", "%(bus)s", "pos", p.x, p.y);
}
if (workspace.cursorPosChanged) workspace.cursorPosChanged.connect(send);
const t = new QTimer();
t.interval = 8;
t.timeout.connect(send);
t.start();
send();
"""


def magnified_png(patch: np.ndarray) -> str:
    """(n, n, 3) RGB patch -> base64 PNG, nearest-neighbour zoomed with the centre pixel boxed."""
    big = np.repeat(np.repeat(patch, ZOOM, axis=0), ZOOM, axis=1)[..., ::-1].copy()
    c0, c1 = RADIUS * ZOOM, (RADIUS + 1) * ZOOM - 1
    cv2.rectangle(big, (c0 - 1, c0 - 1), (c1 + 1, c1 + 1), (0, 0, 0), 1)
    cv2.rectangle(big, (c0 - 2, c0 - 2), (c1 + 2, c1 + 2), (255, 255, 255), 1)
    return base64.b64encode(cv2.imencode(".png", big)[1].tobytes()).decode()


def to_hsv(r, g, b):
    return cv2.cvtColor(np.array([[[b, g, r]]], dtype=np.uint8), cv2.COLOR_BGR2HSV)[0, 0]


def run_windows():
    import ctypes
    from ctypes import wintypes

    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    # without this, cursor coords are scaled on high-DPI displays and miss the real pixel
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    gdi32.GetPixel.restype = wintypes.DWORD
    hdc = user32.GetDC(0)
    pt = wintypes.POINT()
    try:
        while True:
            user32.GetCursorPos(ctypes.byref(pt))
            c = gdi32.GetPixel(hdc, pt.x, pt.y)
            r, g, b = c & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF
            h, s, v = to_hsv(r, g, b)
            print(f"\r({pt.x:5d},{pt.y:5d})  RGB=({r:3d},{g:3d},{b:3d})  HSV=({h:3d},{s:3d},{v:3d})   ",
                  end="", flush=True)
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        print()
    finally:
        user32.ReleaseDC(0, hdc)


class KWinCursor:
    """Latest global cursor position, fed by a temporary KWin script."""

    def __init__(self):
        from jeepney import DBusAddress
        from jeepney.bus_messages import message_bus
        from jeepney.io.blocking import open_dbus_connection

        self.pos = None
        self._srv = open_dbus_connection(bus="SESSION")
        self._srv.send_and_get_reply(message_bus.RequestName(BUS_NAME))
        threading.Thread(target=self._serve, daemon=True).start()

        self._ctl = open_dbus_connection(bus="SESSION")
        self._kwin = DBusAddress("/Scripting", bus_name="org.kde.KWin", interface="org.kde.kwin.Scripting")
        fd, self._js = tempfile.mkstemp(suffix=".js")
        with os.fdopen(fd, "w") as f:
            f.write(_KWIN_JS % {"bus": BUS_NAME})
        self._call("unloadScript", "s", SCRIPT_NAME)  # a previous run that died without cleaning up
        self._call("loadScript", "ss", self._js, SCRIPT_NAME)
        self._call("start", "")

    def _call(self, method, sig, *args):
        from jeepney import new_method_call
        return self._ctl.send_and_get_reply(new_method_call(self._kwin, method, sig, args)).body

    def _serve(self):
        from jeepney import HeaderFields, MessageType, new_method_return
        while True:
            msg = self._srv.receive()
            if msg.header.message_type == MessageType.method_call:
                if msg.header.fields.get(HeaderFields.member) == "pos":
                    self.pos = (int(msg.body[0]), int(msg.body[1]))
                self._srv.send(new_method_return(msg))

    def close(self):
        self._call("unloadScript", "s", SCRIPT_NAME)
        os.unlink(self._js)


def run_linux(append):
    import termios
    import tkinter as tk
    import tty

    import kwingrab
    from screeninfo import get_monitors

    mon = next(m for m in get_monitors() if m.is_primary)
    cam = kwingrab.Camera((0, 0, mon.width, mon.height), output_color="RGB")
    cursor = KWinCursor()

    root = tk.Tk()
    root.overrideredirect(True)  # no frame, no focus, positioned by us
    root.attributes("-topmost", True)
    box = tk.Frame(root, bg="#111111", padx=3, pady=3)
    box.pack()
    lens = tk.Label(box, bg="#111111", bd=0)
    lens.pack()
    text = tk.Label(box, font=("monospace", 9), fg="#f0f0f0", bg="#111111", justify="left")
    text.pack(anchor="w")

    frame = None
    state = {"hsv": None}
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    out = open(append, "a") if append else None
    tty_old = None
    if out and sys.stdin.isatty():
        tty_old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin)
        print(f"Space appends the current h,s,v to {append}; Ctrl+C stops")
    else:
        print("Ctrl+C stops")

    def tick():
        nonlocal frame
        if stop.is_set():
            root.quit()
            return
        new = cam.grab()
        if new is not None:
            frame = new
        pos = cursor.pos
        if frame is not None and pos is not None:
            x = min(max(pos[0] - mon.x, 0), frame.shape[1] - 1)
            y = min(max(pos[1] - mon.y, 0), frame.shape[0] - 1)
            n = 2 * RADIUS + 1
            patch = np.zeros((n, n, 3), np.uint8)  # off-screen part stays black
            y0, x0 = y - RADIUS, x - RADIUS
            sy0, sx0 = max(y0, 0), max(x0, 0)
            sy1, sx1 = min(y0 + n, frame.shape[0]), min(x0 + n, frame.shape[1])
            patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1].get()
            r, g, b = (int(c) for c in patch[RADIUS, RADIUS])
            h, s, v = to_hsv(r, g, b)
            state["hsv"] = (h, s, v)
            img = tk.PhotoImage(data=magnified_png(patch), format="png")
            lens.configure(image=img)
            lens.image = img  # Tk drops images Python no longer references
            text.configure(text=f"HSV {h:3d} {s:3d} {v:3d}\nRGB {r:3d} {g:3d} {b:3d}  ({x},{y})")
            root.update_idletasks()
            w, hgt = root.winfo_reqwidth(), root.winfo_reqheight()
            # flip to the other side of the cursor near the right / bottom edge
            lx = pos[0] + OFFSET if pos[0] + OFFSET + w < mon.x + mon.width else pos[0] - OFFSET - w
            ly = pos[1] + OFFSET if pos[1] + OFFSET + hgt < mon.y + mon.height else pos[1] - OFFSET - hgt
            root.geometry(f"+{lx}+{ly}")
        if out and tty_old and select.select([sys.stdin], [], [], 0)[0]:
            if sys.stdin.read(1) == " " and state["hsv"] is not None:
                out.write("%d,%d,%d\n" % state["hsv"])
                out.flush()
                print("appended %d,%d,%d" % state["hsv"])
        root.after(8, tick)

    try:
        root.after(0, tick)
        root.mainloop()
    finally:
        if tty_old:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, tty_old)
        if out:
            out.close()
        cursor.close()
        cam.release()
        root.destroy()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--append", help="Linux: Space in the terminal appends the current h,s,v to this file")
    args = p.parse_args()
    if sys.platform == "win32":
        run_windows()
    else:
        run_linux(args.append)


if __name__ == "__main__":
    main()

"""Keep an OpenCV window above others on Linux.

cv2.WND_PROP_TOPMOST only works on Windows and macOS; OpenCV's Qt backend ignores it. The
pip OpenCV ships only Qt's xcb plugin, so its windows are X11 (XWayland under a Wayland
session), and KWin honours the EWMH _NET_WM_STATE_ABOVE request for them. This sends that
request through libX11 via ctypes, so nothing extra needs installing.
"""

import ctypes
import ctypes.util
import sys

import cv2

_SUBSTRUCTURE = (1 << 19) | (1 << 20)  # SubstructureNotifyMask | SubstructureRedirectMask
_CLIENT_MESSAGE = 33
_NET_WM_STATE_ADD = 1


class _ClientMessage(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("serial", ctypes.c_ulong), ("send_event", ctypes.c_int),
                ("display", ctypes.c_void_p), ("window", ctypes.c_ulong), ("message_type", ctypes.c_ulong),
                ("format", ctypes.c_int), ("data", ctypes.c_long * 5)]


class _XEvent(ctypes.Union):
    _fields_ = [("xclient", _ClientMessage), ("pad", ctypes.c_long * 24)]


def _load_x11():
    path = ctypes.util.find_library("X11")
    if not path:
        return None
    x = ctypes.CDLL(path)
    x.XOpenDisplay.argtypes, x.XOpenDisplay.restype = [ctypes.c_char_p], ctypes.c_void_p
    x.XDefaultRootWindow.argtypes, x.XDefaultRootWindow.restype = [ctypes.c_void_p], ctypes.c_ulong
    x.XInternAtom.argtypes, x.XInternAtom.restype = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int], ctypes.c_ulong
    x.XQueryTree.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong),
                             ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
                             ctypes.POINTER(ctypes.c_uint)]
    x.XFetchName.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_char_p)]
    x.XFree.argtypes = [ctypes.c_void_p]
    x.XSendEvent.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_long, ctypes.POINTER(_XEvent)]
    x.XFlush.argtypes = [ctypes.c_void_p]
    return x


_x11 = _load_x11() if sys.platform == "linux" else None
_display = None


def _find(x, d, win, title: bytes):
    name = ctypes.c_char_p()
    if x.XFetchName(d, win, ctypes.byref(name)) and name.value:
        found = name.value == title
        x.XFree(name)
        if found:
            return win
    root, parent = ctypes.c_ulong(), ctypes.c_ulong()
    kids, n = ctypes.POINTER(ctypes.c_ulong)(), ctypes.c_uint()
    if not x.XQueryTree(d, win, ctypes.byref(root), ctypes.byref(parent), ctypes.byref(kids), ctypes.byref(n)):
        return None
    try:
        for i in range(n.value):
            hit = _find(x, d, kids[i], title)
            if hit:
                return hit
    finally:
        if kids:
            x.XFree(kids)
    return None


def keep_above(title: str) -> bool:
    """Ask the window manager to keep the window titled `title` above others.
    Returns True once done; call again after the next imshow/waitKey until it does,
    since the window only exists once it has been shown."""
    global _display
    if sys.platform != "linux":
        cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
        return True
    if _x11 is None:
        return True  # no libX11: nothing more to try
    if _display is None:
        _display = _x11.XOpenDisplay(None)
        if not _display:
            return True
    root = _x11.XDefaultRootWindow(_display)
    win = _find(_x11, _display, root, title.encode())
    if not win:
        return False
    ev = _XEvent()
    ev.xclient.type, ev.xclient.send_event = _CLIENT_MESSAGE, 1
    ev.xclient.window, ev.xclient.format = win, 32
    ev.xclient.message_type = _x11.XInternAtom(_display, b"_NET_WM_STATE", 0)
    ev.xclient.data[0] = _NET_WM_STATE_ADD
    ev.xclient.data[1] = _x11.XInternAtom(_display, b"_NET_WM_STATE_ABOVE", 0)
    ev.xclient.data[3] = 1  # request from a normal application
    _x11.XSendEvent(_display, root, 0, _SUBSTRUCTURE, ctypes.byref(ev))
    _x11.XFlush(_display)
    return True

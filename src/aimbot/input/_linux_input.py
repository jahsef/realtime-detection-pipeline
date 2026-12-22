"""Linux stand-in for the parts of win32api / win32con the input code calls.

Key and button state: read from the physical devices with EVIOCGKEY (evdev's
active_keys), one ioctl per device that has the key, so it is as fresh as
GetAsyncKeyState. Mouse output: a uinput virtual mouse, which the compositor and
games see as a real one.

Needs read access to /dev/input/event* and write access to /dev/uinput, i.e. membership
of the `input` group plus a udev rule giving that group /dev/uinput.
"""
import glob
import threading
from types import SimpleNamespace

import evdev
from evdev import ecodes as E

_VIRTUAL_NAME = "realtime-detection-pipeline virtual mouse"
_PERM_HINT = ("needs the 'input' group (and /dev/uinput set to that group); "
              "after adding yourself, log out and back in")

# Windows virtual-key codes, same values as pywin32's win32con, so configs, tests and
# the VK arithmetic in the input code behave identically on both platforms.
_VK = dict(
    VK_LBUTTON=0x01, VK_RBUTTON=0x02, VK_MBUTTON=0x04, VK_XBUTTON1=0x05, VK_XBUTTON2=0x06,
    VK_BACK=0x08, VK_TAB=0x09, VK_RETURN=0x0D, VK_SHIFT=0x10, VK_CONTROL=0x11, VK_MENU=0x12,
    VK_CAPITAL=0x14, VK_ESCAPE=0x1B, VK_SPACE=0x20, VK_PRIOR=0x21, VK_NEXT=0x22, VK_END=0x23,
    VK_HOME=0x24, VK_LEFT=0x25, VK_UP=0x26, VK_RIGHT=0x27, VK_DOWN=0x28, VK_INSERT=0x2D,
    VK_DELETE=0x2E, VK_NUMLOCK=0x90, VK_LSHIFT=0xA0, VK_RSHIFT=0xA1, VK_LCONTROL=0xA2,
    VK_RCONTROL=0xA3, VK_LMENU=0xA4, VK_RMENU=0xA5,
    VK_OEM_1=0xBA, VK_OEM_PLUS=0xBB, VK_OEM_COMMA=0xBC, VK_OEM_MINUS=0xBD, VK_OEM_PERIOD=0xBE,
    VK_OEM_2=0xBF, VK_OEM_3=0xC0, VK_OEM_4=0xDB, VK_OEM_5=0xDC, VK_OEM_6=0xDD, VK_OEM_7=0xDE,
    **{f"VK_F{i}": 0x6F + i for i in range(1, 13)},
)
_MOUSE = dict(MOUSEEVENTF_MOVE=0x0001, MOUSEEVENTF_LEFTDOWN=0x0002, MOUSEEVENTF_LEFTUP=0x0004,
              MOUSEEVENTF_RIGHTDOWN=0x0008, MOUSEEVENTF_RIGHTUP=0x0010)
win32con = SimpleNamespace(**_VK, **_MOUSE)

_v = win32con
# VK -> the evdev codes that count as that key being down
_EVDEV = {
    _v.VK_LBUTTON: (E.BTN_LEFT,), _v.VK_RBUTTON: (E.BTN_RIGHT,), _v.VK_MBUTTON: (E.BTN_MIDDLE,),
    _v.VK_XBUTTON1: (E.BTN_SIDE,), _v.VK_XBUTTON2: (E.BTN_EXTRA,),
    _v.VK_BACK: (E.KEY_BACKSPACE,), _v.VK_TAB: (E.KEY_TAB,), _v.VK_RETURN: (E.KEY_ENTER, E.KEY_KPENTER),
    _v.VK_SHIFT: (E.KEY_LEFTSHIFT, E.KEY_RIGHTSHIFT), _v.VK_CONTROL: (E.KEY_LEFTCTRL, E.KEY_RIGHTCTRL),
    _v.VK_MENU: (E.KEY_LEFTALT, E.KEY_RIGHTALT), _v.VK_CAPITAL: (E.KEY_CAPSLOCK,),
    _v.VK_ESCAPE: (E.KEY_ESC,), _v.VK_SPACE: (E.KEY_SPACE,), _v.VK_PRIOR: (E.KEY_PAGEUP,),
    _v.VK_NEXT: (E.KEY_PAGEDOWN,), _v.VK_END: (E.KEY_END,), _v.VK_HOME: (E.KEY_HOME,),
    _v.VK_LEFT: (E.KEY_LEFT,), _v.VK_UP: (E.KEY_UP,), _v.VK_RIGHT: (E.KEY_RIGHT,), _v.VK_DOWN: (E.KEY_DOWN,),
    _v.VK_INSERT: (E.KEY_INSERT,), _v.VK_DELETE: (E.KEY_DELETE,), _v.VK_NUMLOCK: (E.KEY_NUMLOCK,),
    _v.VK_LSHIFT: (E.KEY_LEFTSHIFT,), _v.VK_RSHIFT: (E.KEY_RIGHTSHIFT,),
    _v.VK_LCONTROL: (E.KEY_LEFTCTRL,), _v.VK_RCONTROL: (E.KEY_RIGHTCTRL,),
    _v.VK_LMENU: (E.KEY_LEFTALT,), _v.VK_RMENU: (E.KEY_RIGHTALT,),
    _v.VK_OEM_1: (E.KEY_SEMICOLON,), _v.VK_OEM_PLUS: (E.KEY_EQUAL,), _v.VK_OEM_COMMA: (E.KEY_COMMA,),
    _v.VK_OEM_MINUS: (E.KEY_MINUS,), _v.VK_OEM_PERIOD: (E.KEY_DOT,), _v.VK_OEM_2: (E.KEY_SLASH,),
    _v.VK_OEM_3: (E.KEY_GRAVE,), _v.VK_OEM_4: (E.KEY_LEFTBRACE,), _v.VK_OEM_5: (E.KEY_BACKSLASH,),
    _v.VK_OEM_6: (E.KEY_RIGHTBRACE,), _v.VK_OEM_7: (E.KEY_APOSTROPHE,),
    **{0x6F + i: (getattr(E, f"KEY_F{i}"),) for i in range(1, 13)},
    **{ord(c): (getattr(E, f"KEY_{c}"),) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"},
}
# VkKeyScan: character -> VK (US layout; shifted characters map to their base key)
_CHAR_VK = {c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz0123456789"}
_CHAR_VK.update({" ": _v.VK_SPACE, ";": _v.VK_OEM_1, "=": _v.VK_OEM_PLUS, ",": _v.VK_OEM_COMMA,
                 "-": _v.VK_OEM_MINUS, ".": _v.VK_OEM_PERIOD, "/": _v.VK_OEM_2, "`": _v.VK_OEM_3,
                 "[": _v.VK_OEM_4, "\\": _v.VK_OEM_5, "]": _v.VK_OEM_6, "'": _v.VK_OEM_7})


class _Win32Api:
    def __init__(self):
        self._lock = threading.Lock()
        self._by_code = None   # evdev code -> devices that can report it
        self._uinput = None

    def _devices(self):
        if self._by_code is None:
            by_code = {}
            denied = 0
            # not evdev.list_devices(): it silently skips nodes we cannot read
            for path in sorted(glob.glob("/dev/input/event*")):
                try:
                    dev = evdev.InputDevice(path)
                except PermissionError:
                    denied += 1
                    continue
                if dev.name == _VIRTUAL_NAME:
                    continue
                for code in dev.capabilities().get(E.EV_KEY, ()):
                    by_code.setdefault(code, []).append(dev)
            if denied:  # a silent miss would read as 'never pressed'
                raise PermissionError(f"cannot read {denied} input devices: {_PERM_HINT}")
            self._by_code = by_code
        return self._by_code

    def GetAsyncKeyState(self, vk: int) -> int:
        by_code = self._devices()
        for code in _EVDEV.get(vk, ()):
            for dev in by_code.get(code, ()):
                if code in dev.active_keys():
                    return 0x8000
        return 0

    def VkKeyScan(self, ch: str) -> int:
        return _CHAR_VK.get(ch.lower(), -1)

    def _mouse(self):
        if self._uinput is None:
            with self._lock:
                if self._uinput is None:
                    caps = {E.EV_REL: [E.REL_X, E.REL_Y], E.EV_KEY: [E.BTN_LEFT, E.BTN_RIGHT, E.BTN_MIDDLE]}
                    try:
                        self._uinput = evdev.UInput(caps, name=_VIRTUAL_NAME)
                    except (PermissionError, evdev.UInputError) as e:
                        raise PermissionError(f"cannot create a virtual mouse ({e}): {_PERM_HINT}") from e
        return self._uinput

    def mouse_event(self, flags: int, dx: int, dy: int, *rest) -> None:
        ui = self._mouse()
        if flags & _v.MOUSEEVENTF_MOVE:
            if dx:
                ui.write(E.EV_REL, E.REL_X, int(dx))
            if dy:
                ui.write(E.EV_REL, E.REL_Y, int(dy))
        for flag, btn, val in ((_v.MOUSEEVENTF_LEFTDOWN, E.BTN_LEFT, 1), (_v.MOUSEEVENTF_LEFTUP, E.BTN_LEFT, 0),
                               (_v.MOUSEEVENTF_RIGHTDOWN, E.BTN_RIGHT, 1), (_v.MOUSEEVENTF_RIGHTUP, E.BTN_RIGHT, 0)):
            if flags & flag:
                ui.write(E.EV_KEY, btn, val)
        ui.syn()


win32api = _Win32Api()

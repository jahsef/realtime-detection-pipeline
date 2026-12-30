"""Physical mouse movement, read alongside the game (Linux: evdev).

Used by the aim controller, to know how much of the camera's motion is the user's hand, and by the
session recorder. Every evdev device with relative X/Y except the bot's own virtual mouse is read
without grabbing, so the game still gets all input. Windows would need Raw Input; until then
start_user_mouse_reader returns None there and the controller runs without hand information.
"""
import platform
import selectors
import threading
import time

from ..utils.utils import log


class UserMouseReader:
    """Physical mouse movement on Linux: every evdev device with relative X/Y except the bot's
    virtual mouse, read without grabbing. Accumulates each device's REL_X / REL_Y until its
    SYN_REPORT and hands (t_ns, dx, dy) to the callback, t_ns converted from the kernel's event
    timestamp to the perf_counter clock."""

    def __init__(self, callback):
        import evdev
        from evdev import ecodes as E
        from ._linux_input import _VIRTUAL_NAME

        self._E = E
        self._cb = callback
        self.devices = []
        for path in evdev.list_devices():
            try:
                dev = evdev.InputDevice(path)
            except OSError:
                continue
            rel = dev.capabilities().get(E.EV_REL, [])
            if dev.name != _VIRTUAL_NAME and E.REL_X in rel and E.REL_Y in rel:
                self.devices.append(dev)
            else:
                dev.close()
        # evdev stamps events with CLOCK_REALTIME by default
        self._offset_ns = time.perf_counter_ns() - time.time_ns()
        self._sel = selectors.DefaultSelector()
        for dev in self.devices:
            self._sel.register(dev, selectors.EVENT_READ)
        self._acc = {dev.fd: [0, 0] for dev in self.devices}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="user-mouse", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        E = self._E
        while not self._stop.is_set():
            for key, _ in self._sel.select(timeout=0.2):
                dev = key.fileobj
                try:
                    events = dev.read()
                except (BlockingIOError, OSError):
                    continue
                acc = self._acc[dev.fd]
                for ev in events:
                    if ev.type == E.EV_REL:
                        if ev.code == E.REL_X:
                            acc[0] += ev.value
                        elif ev.code == E.REL_Y:
                            acc[1] += ev.value
                    elif ev.type == E.EV_SYN and ev.code == E.SYN_REPORT and (acc[0] or acc[1]):
                        t_ns = ev.sec * 1_000_000_000 + ev.usec * 1000 + self._offset_ns
                        self._cb(t_ns, acc[0], acc[1])
                        acc[0] = acc[1] = 0

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        for dev in self.devices:
            dev.close()


def start_user_mouse_reader(callback):
    if platform.system() != "Linux":
        log("physical mouse movement can only be read on Linux", "WARNING")
        return None
    try:
        reader = UserMouseReader(callback)
    except Exception as e:
        log(f"could not read the physical mouse ({e})", "WARNING")
        return None
    names = ", ".join(d.name for d in reader.devices) or "none found"
    log(f"reading physical mouse from: {names}", "INFO")
    return reader

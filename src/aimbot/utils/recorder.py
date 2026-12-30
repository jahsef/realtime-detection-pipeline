"""Session recording for offline analysis of aim and lead (aimbot.py --record).

One folder per session, datasets/recordings/<timestamp>/ by default (datasets/ is gitignored):
  meta.json        config snapshot, screen and capture size, clock, start time
  frames.jsonl     one JSON object per frame, see Aimbot._record_frame for the fields
  bot_mouse.csv    t_ns,dx,dy for every movement the bot sends (aim and recoil pull), stamped
                   when it is actually sent, so the mouse thread's spreading is visible
  user_mouse.csv   t_ns,dx,dy for the physical mouse, fed by the bot's input/user_mouse.py reader
                   (Linux, evdev, kernel timestamps; one row per input report)
  frames/          <i>.png of the capture region at up to image_fps (lossless, fast compression),
                   named by the frames.jsonl frame index so each lines up with its record.
                   scripts/export_recording.py turns them into a video

Every t_ns is time.perf_counter_ns(), so all files share one clock. The frame loop and the mouse
thread only push onto a queue; a writer thread does the formatting and file I/O.
"""
import json
import platform
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .utils import log

_STOP = object()
_MAX_PENDING_IMAGES = 30  # past this the disk is not keeping up: drop images instead of growing memory


class Recorder:
    def __init__(self, out_dir: Path, meta: dict, image_fps: float = 15.0):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        meta = dict(meta, clock="time.perf_counter_ns", start_ns=time.perf_counter_ns(),
                    start_unix=time.time(), platform=platform.system(), image_fps=image_fps)
        (self.out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=_jsonable))
        self._frames = open(self.out_dir / "frames.jsonl", "w")
        self._bot = open(self.out_dir / "bot_mouse.csv", "w")
        self._user = open(self.out_dir / "user_mouse.csv", "w")
        self._bot.write("t_ns,dx,dy\n")
        self._user.write("t_ns,dx,dy\n")
        self.frames = self.bot_events = self.user_events = 0
        self._q = queue.SimpleQueue()
        self._writer = threading.Thread(target=self._write_loop, name="recorder", daemon=True)
        self._writer.start()

        self.images = self.images_dropped = 0
        self._img_period_ns = int(1e9 / image_fps) if image_fps > 0 else None
        self._next_img_ns = 0
        if self._img_period_ns:
            (self.out_dir / "frames").mkdir(exist_ok=True)
            self._img_q = queue.Queue()
            self._img_writer = threading.Thread(target=self._image_loop, name="recorder-images", daemon=True)
            self._img_writer.start()

    # producers: cheap, thread-safe, never block on I/O

    def frame(self, record: dict) -> None:
        self._q.put(("f", record))

    def bot_counts(self, dx: int, dy: int) -> None:
        self._q.put(("b", (time.perf_counter_ns(), dx, dy)))

    def user_counts(self, t_ns: int, dx: int, dy: int) -> None:
        self._q.put(("u", (t_ns, dx, dy)))

    def image(self, i: int, t_ns: int, frame) -> bool:
        """Save frame (H, W, 3 RGB, cupy or numpy) as frames/<i>.png if one is due. Copies it to
        the host here, since the capture buffer is reused; encoding happens on a writer thread."""
        if not self._img_period_ns or t_ns < self._next_img_ns:
            return False
        self._next_img_ns = t_ns + self._img_period_ns
        if self._img_q.qsize() >= _MAX_PENDING_IMAGES:
            self.images_dropped += 1
            return False
        host = frame.get() if hasattr(frame, "get") else np.array(frame, copy=True)
        self._img_q.put((i, host))
        return True

    def _image_loop(self) -> None:
        frames = self.out_dir / "frames"
        while True:
            item = self._img_q.get()
            if item is _STOP:
                break
            i, rgb = item
            cv2.imwrite(str(frames / f"{i:06d}.png"), np.ascontiguousarray(rgb[..., ::-1]),
                        [cv2.IMWRITE_PNG_COMPRESSION, 1])
            self.images += 1

    # writer

    def _write_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is _STOP:
                break
            kind, data = item
            if kind == "f":
                self._frames.write(json.dumps(data, separators=(",", ":"), default=_jsonable) + "\n")
                self.frames += 1
            elif kind == "b":
                self._bot.write("%d,%d,%d\n" % data)
                self.bot_events += 1
            else:
                self._user.write("%d,%d,%d\n" % data)
                self.user_events += 1

    def close(self) -> None:
        self._q.put(_STOP)
        self._writer.join(timeout=5.0)
        if self._img_period_ns:
            self._img_q.put(_STOP)
            self._img_writer.join(timeout=60.0)  # let pending PNGs finish
        for f in (self._frames, self._bot, self._user):
            f.close()
        log(f"recording saved to {self.out_dir}: {self.frames} frames, {self.bot_events} bot mouse "
            f"events, {self.user_events} user mouse events, {self.images} images"
            + (f" ({self.images_dropped} dropped, disk too slow)" if self.images_dropped else ""), "INFO")


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not JSON serialisable: {type(x)}")

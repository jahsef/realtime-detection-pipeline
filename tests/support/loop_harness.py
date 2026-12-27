"""Drives the post-detection half of the real main loop over a scripted detection stream.

Calls Aimbot._stage_track / _stage_aim / _stage_render directly — the same methods
main_serial() and main_async() use — so this exercises production code rather than a
copy of it. Only the capture and GPU stages are stubbed out.
"""

import threading

import numpy as np
from ultralytics.utils.ops import xyxy2xywh

from src.aimbot import bootstrap
from src.aimbot.aimbot import Aimbot
from src.aimbot.data_parsing import targetselector
from tests.support.fakes import FakeFPS, RecordingMouse


class FakeInput:
    """InputDetector stand-in with directly settable state."""

    def __init__(self, rmb=True, toggled=True):
        self.is_rmb_pressed = rmb
        self.is_toggled = toggled
        self.is_lmb_pressed = False

    def stop(self):
        pass


def bare_aimbot(cfg, *, tracker=None, mousemover=None, inputdetector=None, fps=144.0,
                hw_capture=(640, 640), screen_hw=(1440, 2560), pipeline=None, camera=None):
    """An Aimbot that skips __init__, so no real camera, engines or input devices. The
    loop state at the bottom mirrors the end of Aimbot.__init__: keep the two in step.
    This is the only place tests build one."""
    bot = object.__new__(Aimbot)
    bot.cfg = cfg
    bot.camera = camera
    bot.pipeline = pipeline
    bot.tracker = tracker if tracker is not None else bootstrap.create_tracker(cfg, ".engine")
    bot.fps_tracker = FakeFPS(fps)
    bot.mousemover = mousemover if mousemover is not None else RecordingMouse()
    bot.inputdetector = inputdetector if inputdetector is not None else FakeInput()
    bot.gui_manager = None
    bot.target_selector = targetselector.TargetSelector(
        cfg=cfg, detection_window_dim=hw_capture, screen_hw=screen_hw,
        fps_tracker=bot.fps_tracker)

    bot._frame_count = 0
    bot._route_lock = threading.Lock()
    bot._stop = threading.Event()
    bot._worker_error = None
    bot._detect_ema = 0.0
    bot._grab_ema = 0.0
    bot._starve_ema = 0.0
    bot._lmb_was_down = False
    return bot


class LoopHarness:
    def __init__(self, cfg, tracker, hw_capture=(640, 640), screen_hw=(1440, 2560), fps=144.0,
                 mousemover=None):
        self.cfg = cfg
        self.bot = bare_aimbot(cfg, tracker=tracker, mousemover=mousemover, fps=fps,
                               hw_capture=hw_capture, screen_hw=screen_hw)
        self.tracker = tracker
        self.fps_tracker = self.bot.fps_tracker
        self.mousemover = self.bot.mousemover
        self.inputdetector = self.bot.inputdetector
        self.target_selector = self.bot.target_selector

    @property
    def frames(self):
        return self.bot._frame_count

    def step(self, dets, bypass_rows=None, *, active=True, ads=True):
        """dets: (N, 6) xyxy detector rows. Returns (raw_deltas, scaled_deltas)."""
        self.inputdetector.is_rmb_pressed = ads
        # _stage_detect's tail, minus the GPU work it wraps
        results = np.array(dets, dtype=np.float32, copy=True).reshape(-1, 6)
        results[:, 0:4] = xyxy2xywh(results[:, 0:4])
        bypass = (np.asarray(bypass_rows, dtype=np.float32).reshape(-1, 6)
                  if bypass_rows is not None and len(bypass_rows)
                  else np.empty((0, 6), dtype=np.float32))

        tracked = self.bot._stage_track(results, bypass)
        raw, scaled = self.bot._stage_aim(tracked, active)
        self.bot._stage_render(None, tracked, raw, scaled)
        self.tracked = tracked
        return raw, scaled

    @property
    def moves(self):
        return [m for m, _ in self.mousemover.moves]

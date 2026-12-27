"""Smoke tests against the REAL camera and REAL engines.

Everything else stubs the camera and the pipeline. These actually start the thing up,
run it for a second or two, and check it does work at a sane rate. Mouse output is stubbed
suite-wide (tests/conftest.py), so nothing here moves the cursor.
"""

import time

import numpy as np
import pytest

from src.aimbot.aimbot import Aimbot

pytestmark = [pytest.mark.gpu, pytest.mark.engine, pytest.mark.slow]

RUN_S = 1.5


class ForcedInput:
    """Aiming, so the inactive throttle never sleeps the loop."""

    def __init__(self, rmb=True):
        self.is_rmb_pressed = rmb
        self.is_toggled = True
        self.is_lmb_pressed = False

    def stop(self):
        pass


@pytest.fixture(scope="module")
def bot(repo_root):
    b = Aimbot(str(repo_root / "config" / "cfg.json"))
    b.cfg["logging"]["print_fps"] = False
    b.inputdetector = ForcedInput()
    yield b
    b.cleanup()


@pytest.fixture(scope="module", autouse=True)
def live_desktop(bot):
    """The capture backends (DXGI duplication, KWin's screencast) only emit a frame when
    screen content actually changes. On an idle desktop the camera returns None forever, so these tests would
    measure nothing and fail for reasons that have nothing to do with the code. Skip
    instead, and say why — run them while the game (or anything animating) is on screen.
    """
    got = 0
    end = time.perf_counter() + 3.0
    while time.perf_counter() < end and got < 5:
        if bot._stage_capture() is not None:
            got += 1
    if got < 5:
        pytest.skip(f"desktop is static (camera gave {got} frames in 3s) — "
                    "run these with something animating on screen")


def run_serial(bot, duration):
    n = 0
    end = time.perf_counter() + duration
    while time.perf_counter() < end:
        n += bot._step(True) is not None
    return n


def first_frame(bot):
    frame = None
    deadline = time.perf_counter() + 3.0
    while frame is None and time.perf_counter() < deadline:
        frame = bot._stage_capture()
    assert frame is not None, "camera never produced a frame"
    return frame


class TestRealCamera:
    def test_camera_yields_a_frame_of_the_right_shape(self, bot):
        frame = first_frame(bot)
        assert frame.shape == (*bot.base_hw_capture, 3)

    def test_zero_copy_capture_matches_grab_then_preprocess(self, bot):
        """The fused capture kernel writes the RGB frame and the engine input from the
        mapped screen texture. Both must equal the plain path on the same frame."""
        kwingrab = pytest.importorskip("kwingrab")
        cam, model = bot.camera, bot.pipeline.base_model
        if not hasattr(cam, "grab_into"):
            pytest.skip("camera has no zero-copy grab")
        first_frame(bot)
        assert model._fused, "kwingrab + engine should take the zero-copy path"
        for _ in range(20):  # retry if a new screen frame lands between the two grabs
            pts = cam.stats()[2]
            kwingrab._lib.kg_refresh(cam._h)  # serve the same frame to both paths
            fused = bot._stage_capture().copy()
            engine_in = model.model.input_buffer.copy()
            kwingrab._lib.kg_refresh(cam._h)
            plain = cam.grab()
            if cam.stats()[2] == pts:
                break
        else:
            pytest.skip("screen kept changing; could not grab one frame twice")
        np.testing.assert_array_equal(fused.get(), plain.get())
        np.testing.assert_array_equal(engine_in.get(), model._preprocess_cp(plain).get())


class TestRealPipeline:
    def test_one_real_frame_through_every_stage(self, bot):
        frame = first_frame(bot)
        results, bypass = bot._stage_detect(frame)
        assert results.ndim == 2 and results.shape[1] == 6
        assert bypass.ndim == 2 and bypass.shape[1] == 6
        tracked = bot._stage_track(results, bypass)
        assert tracked.ndim == 2 and tracked.shape[1] == 10
        raw, scaled = bot._stage_aim(tracked, aimbot_active=True)
        assert len(raw) == 2 and len(scaled) == 2

    def test_serial_loop_keeps_running(self, bot):
        """No absolute fps assertion: DXGI only emits frames when screen content
        changes, so on an idle desktop the loop is camera-starved and its rate says
        nothing about the code. Only catastrophic breakage is worth catching here."""
        run_serial(bot, 0.4)  # warm
        n = run_serial(bot, RUN_S)
        assert n > 0, "serial loop produced no frames at all"
        assert n / RUN_S > 5, f"serial loop managed only {n / RUN_S:.1f} fps"

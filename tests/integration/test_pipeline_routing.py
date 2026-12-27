"""DetectionPipeline.run and crosshair splitting, with stubbed models. No .engine files."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from src.aimbot.engine.detection_pipeline import DetectionPipeline  # noqa: E402
from tests.support.fakes import det_rows  # noqa: E402

pytestmark = pytest.mark.gpu


class StubEngine:
    def __init__(self, log, out):
        self.log, self.out = log, out

    def inference_np(self, src):
        self.log.append("engine")
        return self.out


class StubBase:
    def __init__(self, log, out):
        self.model = StubEngine(log, out)
        self.model_ext = ".engine"
        self.log = log

    def _preprocess_cp(self, frame):
        self.log.append("preprocess")
        return frame


def make_pipeline(log, base_out=None):
    p = object.__new__(DetectionPipeline)
    p.base_model = StubBase(log, det_rows([]) if base_out is None else base_out)
    p.conf_threshold = 0.25
    p.hsv_detector = None
    p.hsv_bypass_tracker = True
    p.cfg = {"targeting_settings": {"crosshair_cls_id": 2, "model_predict_crosshair": False}}
    return p


class TestRun:
    def test_preprocesses_then_runs_the_engine(self):
        log = []
        make_pipeline(log).run(cp.zeros((640, 640, 3), dtype=cp.uint8))
        assert log == ["preprocess", "engine"]

    def test_hsv_is_queued_ahead_of_the_engine(self):
        """begin() goes before the engine on the same stream, so finish() costs no extra sync."""
        log = []
        p = make_pipeline(log)
        p.hsv_detector = type("D", (), {"begin": staticmethod(lambda f: log.append("hsv begin")),
                                        "finish": staticmethod(lambda: (log.append("hsv finish"), det_rows([]))[1])})()
        p.run(cp.zeros((640, 640, 3), dtype=cp.uint8))
        assert log == ["hsv begin", "preprocess", "engine", "hsv finish"]

    def test_returns_engine_rows_minus_model_crosshairs(self):
        dets = det_rows([[0, 0, 10, 10, 0.9, 0], [5, 5, 15, 15, 0.9, 2]])
        out, bypass = make_pipeline([], dets).run(cp.zeros((640, 640, 3), dtype=cp.uint8))
        assert out.shape[0] == 1 and out[0, 5] == 0 and bypass.shape == (0, 6)


class TestCrosshairRouting:
    def _pipeline(self, hsv_row, *, bypass, model_predicts=False):
        p = make_pipeline([])
        p.hsv_bypass_tracker = bypass
        p.cfg["targeting_settings"]["model_predict_crosshair"] = model_predicts
        p.hsv_detector = type("D", (), {"begin": staticmethod(lambda f: None),
                                        "finish": staticmethod(lambda: hsv_row)})()
        return p

    def test_model_crosshair_rows_dropped_when_disabled(self):
        p = self._pipeline(det_rows([]), bypass=True, model_predicts=False)
        dets = det_rows([[0, 0, 10, 10, 0.9, 0], [5, 5, 15, 15, 0.9, 2]])
        out, bypass = p._apply_crosshair_routing(dets)
        assert out.shape[0] == 1 and out[0, 5] == 0
        assert bypass.shape == (0, 6)

    def test_model_crosshair_rows_kept_when_enabled(self):
        p = self._pipeline(det_rows([]), bypass=True, model_predicts=True)
        dets = det_rows([[0, 0, 10, 10, 0.9, 0], [5, 5, 15, 15, 0.9, 2]])
        out, _ = p._apply_crosshair_routing(dets)
        assert out.shape[0] == 2

    def test_hsv_row_bypasses_tracker(self):
        hsv = det_rows([[100, 100, 164, 164, 1.0, 2]])
        p = self._pipeline(hsv, bypass=True)
        out, bypass = p._apply_crosshair_routing(det_rows([[0, 0, 10, 10, 0.9, 0]]))
        assert out.shape[0] == 1, "hsv row must not reach the tracker"
        np.testing.assert_array_equal(bypass, hsv)

    def test_hsv_row_joins_tracker_input_when_not_bypassing(self):
        hsv = det_rows([[100, 100, 164, 164, 1.0, 2]])
        p = self._pipeline(hsv, bypass=False)
        out, bypass = p._apply_crosshair_routing(det_rows([[0, 0, 10, 10, 0.9, 0]]))
        assert out.shape[0] == 2
        assert bypass.shape == (0, 6)

    def test_empty_hsv_result_is_a_noop(self):
        p = self._pipeline(det_rows([]), bypass=True)
        dets = det_rows([[0, 0, 10, 10, 0.9, 0]])
        out, bypass = p._apply_crosshair_routing(dets)
        assert out.shape[0] == 1 and bypass.shape == (0, 6)

    def test_no_hsv_detector_is_a_noop(self):
        p = make_pipeline([])
        dets = det_rows([[0, 0, 10, 10, 0.9, 0]])
        out, bypass = p._apply_crosshair_routing(dets)
        assert out.shape[0] == 1 and bypass.shape == (0, 6)

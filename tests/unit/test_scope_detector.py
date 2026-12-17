import importlib.util
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
cv2 = pytest.importorskip("cv2")

from src.aimbot.engine.hsv_crosshair import _HSV_BOX_SIZE, HSVCrosshairDetector  # noqa: E402
from src.aimbot.engine.scope_crosshair import ScopeCrosshairDetector, ScopeRedDotDetector  # noqa: E402
from tests.support.fakes import crosshair_frame  # noqa: E402

pytestmark = pytest.mark.gpu

ROOT = Path(__file__).resolve().parents[2]
FRAME_HW = (640, 640)
CLS_ID = 2

_spec = importlib.util.spec_from_file_location("scope_cross", ROOT / "src" / "tests" / "scope_cross.py")
proto = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(proto)


def sky_frame(seed=0):
    rng = np.random.default_rng(seed)
    f = np.empty((*FRAME_HW, 3), np.uint8)
    f[:] = (200, 190, 170)
    f[400:] = (120, 110, 100)
    noise = rng.integers(-6, 7, f.shape)
    return np.clip(f.astype(int) + noise, 0, 255).astype(np.uint8)


def draw_cross(f, cx, cy, thickness=1, top=True):
    h, w = f.shape[:2]
    cv2.line(f, (0, cy), (w - 1, cy), (15, 15, 15), thickness)
    cv2.line(f, (cx, cy if not top else 0), (cx, h - 1), (15, 15, 15), thickness)
    return f


def detect(f):
    return ScopeCrosshairDetector(CLS_ID, FRAME_HW).detect(cp.asarray(f))


def box_center(row):
    return (row[0, 0] + row[0, 2]) / 2, (row[0, 1] + row[0, 3]) / 2


class TestScopeDetector:
    def test_finds_a_centered_cross(self):
        row = detect(draw_cross(sky_frame(), 320, 320))
        assert row.shape == (1, 6)
        cx, cy = box_center(row)
        assert abs(cx - 320) < 1 and abs(cy - 320) < 1

    def test_coords_are_full_frame(self):
        cx, cy = box_center(detect(draw_cross(sky_frame(), 300, 340)))
        assert abs(cx - 300) < 1 and abs(cy - 340) < 1

    def test_row_format(self):
        x1, y1, x2, y2, conf, cls = detect(draw_cross(sky_frame(), 320, 320))[0]
        assert conf == 1.0 and cls == CLS_ID
        assert x2 - x1 == pytest.approx(_HSV_BOX_SIZE)

    def test_thick_bars_detected(self):
        assert detect(draw_cross(sky_frame(), 320, 320, thickness=14)).shape == (1, 6)

    def test_t_scope_detected(self):
        assert detect(draw_cross(sky_frame(), 320, 320, top=False)).shape == (1, 6)

    def test_upside_down_t_rejected(self):
        f = sky_frame()
        cv2.line(f, (0, 320), (639, 320), (15, 15, 15), 1)
        cv2.line(f, (320, 0), (320, 320), (15, 15, 15), 1)
        assert detect(f).shape == (0, 6)

    def test_plain_scene_returns_no_rows(self):
        out = detect(sky_frame())
        assert out.shape == (0, 6) and out.dtype == np.float32


def _compare(det, bgr):
    pt, (fx, fy), (v, h) = proto.detect(proto.center_crop(bgr))
    rgb = cp.asarray(np.ascontiguousarray(bgr[..., ::-1]))
    y0, x0 = (bgr.shape[0] - proto.CROP) // 2, (bgr.shape[1] - proto.CROP) // 2
    gpt, (gfx, gfy) = det.process_roi(rgb[y0:y0 + proto.CROP, x0:x0 + proto.CROP])
    gv, gh = (cp.asnumpy(m).astype(bool) for m in det.masks)
    np.testing.assert_array_equal(gv, v)
    np.testing.assert_array_equal(gh, h)
    assert (pt is None) == (gpt is None)
    if pt is not None:
        np.testing.assert_allclose(gpt, pt)
    assert gfx == pytest.approx(fx) and gfy == pytest.approx(fy)


class TestMatchesPrototype:
    @pytest.mark.parametrize("seed", range(5))
    def test_synthetic(self, seed):
        f = draw_cross(sky_frame(seed), 310 + seed * 7, 330 - seed * 5, thickness=1 + seed * 3)
        _compare(ScopeCrosshairDetector(CLS_ID, FRAME_HW), f)

    @pytest.mark.slow
    def test_labeled_frames(self):
        frames = sorted((proto.DATA / "frames").glob("*.png"))
        if not frames:
            pytest.skip("scope frames not extracted (gitignored)")
        det = ScopeCrosshairDetector(CLS_ID, FRAME_HW)
        for f in frames:
            _compare(det, cv2.imread(str(f)))


class TestScopeRedDot:
    def _det(self):
        return ScopeRedDotDetector(CLS_ID, FRAME_HW, (240, 240))

    def test_scope_cross_wins(self):
        f = cp.asarray(draw_cross(sky_frame(), 310, 330))
        got = self._det().detect(f)
        np.testing.assert_allclose(got, ScopeCrosshairDetector(CLS_ID, FRAME_HW).detect(f))

    def test_falls_back_to_red_dot(self):
        f = cp.asarray(crosshair_frame(*FRAME_HW, 300, 340))
        want = HSVCrosshairDetector("heuristic_spam", CLS_ID, FRAME_HW, (240, 240)).detect(f)
        assert want.shape == (1, 6)
        np.testing.assert_allclose(self._det().detect(f), want, rtol=1e-6)

    def test_nothing_found(self):
        assert self._det().detect(cp.asarray(sky_frame())).shape == (0, 6)

    def test_repeated_frames_stay_consistent(self):
        det = self._det()
        cross = cp.asarray(draw_cross(sky_frame(), 310, 330))
        dot = cp.asarray(crosshair_frame(*FRAME_HW, 300, 340))
        first = [det.detect(cross), det.detect(dot)]
        for _ in range(5):
            np.testing.assert_array_equal(det.detect(cross), first[0])
            np.testing.assert_array_equal(det.detect(dot), first[1])

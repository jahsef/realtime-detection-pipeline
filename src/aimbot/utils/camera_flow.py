"""Camera turn from the image alone: per-tile phase correlation between consecutive frames, with
a confidence-weighted median as the consensus. Used by scripts/demo_camera_flow.py,
scripts/demo_recoil.py and the bot's --record (flow per frame, for recoil analysis)."""

import cupy as cp
import numpy as np

# one thread per tile: peak of the correlation surface, parabolic sub-pixel fit on each axis,
# wrap to a signed shift. Replaces ~30 small CuPy launches (~1.1 ms) with one.
_PEAK = cp.RawKernel(r"""
extern "C" __global__ void peak(const float* r, int T, int th, int tw, float* out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float* s = r + (long long)t * th * tw;
    int k = 0; float c = s[0];
    for (int i = 1; i < th * tw; ++i) if (s[i] > c) { c = s[i]; k = i; }
    int py = k / tw, px = k % tw;
    float ym = s[((py - 1 + th) % th) * tw + px], yp = s[((py + 1) % th) * tw + px];
    float xm = s[py * tw + (px - 1 + tw) % tw],   xp = s[py * tw + (px + 1) % tw];
    float sy = (ym - yp) / (2.f * (ym - 2.f * c + yp) - 1e-9f);
    float sx = (xm - xp) / (2.f * (xm - 2.f * c + xp) - 1e-9f);
    sy = fminf(0.5f, fmaxf(-0.5f, sy)); sx = fminf(0.5f, fmaxf(-0.5f, sx));
    out[3 * t + 0] = (px > tw / 2 ? px - tw : px) + sx;
    out[3 * t + 1] = (py > th / 2 ? py - th : py) + sy;
    out[3 * t + 2] = c;
}
""", "peak")

# normalised cross-power spectrum in one pass
_NORM_CROSS = cp.ElementwiseKernel(
    "complex64 a, complex64 b", "complex64 c",
    "c = a * conj(b); c = c / (abs(c) + 1e-9f)", "norm_cross")

_GREY = cp.asarray([0.299, 0.587, 0.114], dtype=cp.float32)


class TileFlow:
    """Per-tile phase correlation between consecutive frames, plus a weighted-median consensus."""

    STATIC_PX = 0.25       # a tile moving less than this (downscaled px) counts as static
    MOVING_SHARE = 1 / 3   # static tiles sit out when at least this share of voting tiles move

    def __init__(self, frame_hw, down, grid, min_conf=0.2):
        self.down = down
        self.gh, self.gw = grid
        h, w = frame_hw[0] // down, frame_hw[1] // down
        self.th, self.tw = h // self.gh, w // self.gw
        self.h, self.w = self.th * self.gh, self.tw * self.gw  # cropped to whole tiles
        win = np.outer(np.hanning(self.th), np.hanning(self.tw)).astype(np.float32)
        self.win = cp.asarray(win)
        self.min_conf = min_conf
        self.prev = None
        self.grey = None  # last downscaled frame, for display

    def _tiles(self, rgb):
        h0, w0 = self.h * self.down, self.w * self.down
        g = rgb[:h0, :w0].astype(cp.float32) @ _GREY
        g = g.reshape(self.h, self.down, self.w, self.down).mean(axis=(1, 3))
        self.grey = g
        t = g.reshape(self.gh, self.th, self.gw, self.tw).transpose(0, 2, 1, 3).reshape(-1, self.th, self.tw)
        t = t - t.mean(axis=(1, 2), keepdims=True)
        return cp.fft.rfft2(t * self.win)

    def update(self, rgb):
        """Returns (turn_xy in capture px, per-tile shifts (T, 2) in downscaled px, conf (T,),
        static (T,) bool = voting tiles left out as static), or None on the first frame."""
        spec = self._tiles(rgb)
        prev, self.prev = self.prev, spec
        if prev is None:
            return None
        cross = _NORM_CROSS(spec, prev)
        r = cp.ascontiguousarray(cp.fft.irfft2(cross, s=(self.th, self.tw)), dtype=cp.float32)
        T = r.shape[0]                                                   # (T, th, tw), peak at the shift
        out = cp.empty((T, 3), cp.float32)
        _PEAK(((T + 127) // 128,), (128,), (r, cp.int32(T), cp.int32(self.th), cp.int32(self.tw), out))
        o = cp.asnumpy(out).astype(np.float64)
        shifts = o[:, :2]                                                # content shift, downscaled px
        conf = o[:, 2]
        ok = conf >= self.min_conf
        static = np.zeros(len(conf), dtype=bool)
        if not ok.any():
            return np.zeros(2), shifts, conf, static
        # screen-fixed tiles (gun, HUD, reticle) read ~0 whatever the camera does; when enough of
        # the frame is moving they are left out instead of dragging the median toward zero. If
        # most tiles are still, the camera is still and they vote as usual.
        moving = ok & (np.hypot(*shifts.T) >= self.STATIC_PX)
        if moving.sum() >= self.MOVING_SHARE * ok.sum():
            static = ok & ~moving
            ok = moving
        turn = -np.array([weighted_median(shifts[ok, 0], conf[ok]), weighted_median(shifts[ok, 1], conf[ok])])
        return turn * self.down, shifts, conf, static


def weighted_median(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, cw[-1] / 2)])

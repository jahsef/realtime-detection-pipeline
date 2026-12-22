import cupy as cp
import numpy as np

from .hsv_crosshair import _GAUSS_EDGE_FACTOR, _HSV_BOX_SIZE, HSVCrosshairDetector

# all thresholds were tuned at this crop on data/scope_hsv_template_shenanigans (see src/tests/scope_cross.py)
_SCOPE_CROP = 400
_SCOPE_KS = (4, 12)
_SCOPE_CONTRAST = 25
_SCOPE_DARK_MAX = 130
_SCOPE_MIN_FRAC = 0.25
_SCOPE_MIN_ARM = 0.05
_SCOPE_MAX_OFFSET = 0.3
_SCOPE_MIN_RUN = 12

_TILE = 32
_TILE_THREADS = 256

# One launch. Each block owns a TILE x TILE patch: it computes gray for the patch plus a halo in
# shared memory, the raw line masks the opening needs, then the opened masks and per-block line
# counts. The last block to finish (atomic ticket) runs the peak/arm checks and resets the counters,
# so no second launch or device-wide barrier is needed.
# Gray and the opening reproduce cv2 exactly (BGR2GRAY fixed point; erode then dilate with a 1xR
# kernel, anchor R/2, erode border = 1, dilate border = 0) because tests/unit/test_scope_detector.py
# checks this against the numpy/cv2 prototype.
_SCOPE_SRC = r"""
#define TILE %(tile)d
#define KMAX %(kmax)d
#define RUN %(run)d
#define RA (RUN / 2)
#define RB (RUN - 1 - RA)
#define VHALO_LO (2 * RA)
#define VHALO_HI (2 * RB)
#define GH (TILE + 2 * KMAX + VHALO_LO + VHALO_HI)
#define GOFF (KMAX + VHALO_LO)
#define RH (TILE + VHALO_LO + VHALO_HI)

__device__ __forceinline__ int gray_at(const unsigned char* rgb, int y, int x, int pitch) {
    int base = (y * pitch + x) * 3;
    return (rgb[base + 2] * 1868 + rgb[base + 1] * 9617 + rgb[base] * 4899 + 8192) >> 14;
}

__device__ __forceinline__ unsigned char raw_line(const unsigned char* g, int idx, int step,
                                                  int k0, int k1, int contrast, int dark_max) {
    int c = g[idx];
    if (c >= dark_max) return 0;
    int a = min(g[idx - k0 * step], g[idx + k0 * step]);
    int b = min(g[idx - k1 * step], g[idx + k1 * step]);
    return (a - c > contrast) || (b - c > contrast);
}

// bit j of the window is raw at p - 2*RA + j (out of image = 1); eroded(p - RA + i) is bits i..i+RUN-1
__device__ __forceinline__ unsigned char open_bits(unsigned int bits, int p, int len) {
    const unsigned int full = (1u << RUN) - 1;
    for (int i = 0; i < RUN; ++i) {
        int t = p - RA + i;
        if (t >= 0 && t < len && ((bits >> i) & full) == full) return 1;
    }
    return 0;
}

extern "C" __global__
void scope_cross(const unsigned char* __restrict__ rgb,
                 unsigned char* __restrict__ vmask, unsigned char* __restrict__ hmask,
                 int* __restrict__ counts, unsigned int* __restrict__ ticket,
                 const double* __restrict__ prior_x, const double* __restrict__ prior_y,
                 double* __restrict__ out,
                 const int H, const int W, const int pitch,
                 const int k0, const int k1, const int contrast, const int dark_max,
                 const double min_frac, const double min_arm, const double max_offset) {
    __shared__ unsigned char g[GH * GH];
    __shared__ unsigned char vr[RH * TILE];
    __shared__ unsigned char hr[TILE * RH];
    __shared__ int ccnt[TILE], rcnt[TILE];
    __shared__ bool is_last;

    const int tid = threadIdx.x, nt = blockDim.x;
    const int y0 = blockIdx.y * TILE, x0 = blockIdx.x * TILE;
    const int gy0 = y0 - GOFF, gx0 = x0 - GOFF;

    for (int i = tid; i < GH * GH; i += nt) {
        int r = i / GH, c = i - r * GH;
        int yy = min(max(gy0 + r, 0), H - 1), xx = min(max(gx0 + c, 0), W - 1);
        g[i] = (unsigned char)gray_at(rgb, yy, xx, pitch);
    }
    if (tid < TILE) { ccnt[tid] = 0; rcnt[tid] = 0; }
    __syncthreads();

    // vr: rows [y0 - 2RA, y0 + TILE + 2RB) x tile cols; hr: tile rows x cols [x0 - 2RA, x0 + TILE + 2RB)
    for (int i = tid; i < RH * TILE; i += nt) {
        int r = i / TILE, c = i - r * TILE;
        int gi = (r + KMAX) * GH + (c + GOFF);
        vr[i] = raw_line(g, gi, 1, k0, k1, contrast, dark_max);
        int r2 = i / RH, c2 = i - r2 * RH;
        int gi2 = (r2 + GOFF) * GH + (c2 + KMAX);
        hr[i] = raw_line(g, gi2, GH, k0, k1, contrast, dark_max);
    }
    __syncthreads();

    for (int i = tid; i < TILE * TILE; i += nt) {
        int ty = i / TILE, tx = i - ty * TILE;
        int y = y0 + ty, x = x0 + tx;
        if (y >= H || x >= W) continue;
        unsigned int vb = 0, hb = 0;
        for (int j = 0; j < 2 * RUN - 1; ++j) {
            int qy = y - 2 * RA + j, qx = x - 2 * RA + j;
            if (qy < 0 || qy >= H || vr[(ty + j) * TILE + tx]) vb |= 1u << j;
            if (qx < 0 || qx >= W || hr[ty * RH + tx + j]) hb |= 1u << j;
        }
        unsigned char v = open_bits(vb, y, H), h = open_bits(hb, x, W);
        vmask[y * W + x] = v;
        hmask[y * W + x] = h;
        if (v) atomicAdd(&ccnt[tx], 1);
        if (h) atomicAdd(&rcnt[ty], 1);
    }
    __syncthreads();

    if (tid < TILE) {
        if (ccnt[tid]) atomicAdd(&counts[x0 + tid], ccnt[tid]);
        if (rcnt[tid]) atomicAdd(&counts[W + y0 + tid], rcnt[tid]);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) is_last = atomicAdd(ticket, 1) == gridDim.x * gridDim.y - 1;
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    __shared__ int arms[3];
    __shared__ int s_xi, s_yi;
    __shared__ double s_cx, s_cy, s_fx, s_fy;
    if (tid < 3) arms[tid] = 0;

    // warp 0 scores columns, warp 1 rows; ties go to the lower index like np.argmax
    if (tid < 64) {
        int axis = tid >> 5, lane = tid & 31;
        const int* cnt = axis == 0 ? counts : counts + W;
        const double* prior = axis == 0 ? prior_x : prior_y;
        int len = axis == 0 ? W : H;
        int best = len;
        double best_s = -1.0;
        for (int i = lane; i < len; i += 32) {
            double s = __ldcg(cnt + i) * prior[i];
            if (s > best_s) { best_s = s; best = i; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            double os = __shfl_down_sync(0xffffffff, best_s, off);
            int ob = __shfl_down_sync(0xffffffff, best, off);
            if (os > best_s || (os == best_s && ob < best)) { best_s = os; best = ob; }
        }
        if (lane == 0) {
            int lo = max(0, best - 2), hi = min(len, best + 3);
            double cs = 0.0, ws = 0.0;
            for (int i = lo; i < hi; ++i) { int ci = __ldcg(cnt + i); cs += ci; ws += (double)ci * i; }
            double c = cs == 0.0 ? (double)best : ws / cs;
            double frac = (double)__ldcg(cnt + best) / (axis == 0 ? H : W);
            if (axis == 0) { s_cx = c; s_fx = frac; s_xi = (int)rint(c); }
            else           { s_cy = c; s_fy = frac; s_yi = (int)rint(c); }
        }
    }
    __syncthreads();

    const int xi = s_xi, yi = s_yi;
    for (int y = tid; y < H; y += nt) {
        bool any = false;
        for (int x = max(0, xi - 2); x < min(W, xi + 3); ++x) any |= __ldcg(vmask + y * W + x) != 0;
        if (any && y >= yi) atomicAdd(&arms[0], 1);
    }
    for (int x = tid; x < W; x += nt) {
        bool any = false;
        for (int y = max(0, yi - 2); y < min(H, yi + 3); ++y) any |= __ldcg(hmask + y * W + x) != 0;
        if (any) atomicAdd(&arms[x < xi ? 1 : 2], 1);
    }
    __syncthreads();

    for (int i = tid; i < H + W; i += nt) counts[i] = 0;
    if (tid == 0) {
        double arm = fmin((double)arms[0] / H, fmin((double)arms[1] / W, (double)arms[2] / W));
        double off = fmax(fabs(s_cx - (W - 1) * 0.5) / W, fabs(s_cy - (H - 1) * 0.5) / H);
        int found = s_fx >= min_frac && s_fy >= min_frac && arm >= min_arm && off <= max_offset;
        out[0] = s_cx; out[1] = s_cy; out[2] = s_fx; out[3] = s_fy; out[4] = found;
        *ticket = 0;
    }
}
"""
_SCOPE_KERNEL = cp.RawKernel(
    _SCOPE_SRC % {"tile": _TILE, "kmax": max(_SCOPE_KS), "run": _SCOPE_MIN_RUN}, "scope_cross")


class ScopeCrosshairDetector:
    def __init__(self, crosshair_cls_id: int, frame_hw: tuple[int, int]):
        self.crosshair_cls_id = int(crosshair_cls_id)
        self.frame_h, self.frame_w = int(frame_hw[0]), int(frame_hw[1])
        self.roi = min(_SCOPE_CROP, self.frame_h, self.frame_w)
        self._y0 = (self.frame_h - self.roi) // 2
        self._x0 = (self.frame_w - self.roi) // 2
        shape = (self.roi, self.roi)
        self._vmask = cp.empty(shape, dtype=cp.uint8)
        self._hmask = cp.empty(shape, dtype=cp.uint8)
        # zeroed once here; the kernel's last block re-zeroes both after each launch
        self._counts = cp.zeros(2 * self.roi, dtype=cp.int32)
        self._ticket = cp.zeros(1, dtype=cp.uint32)
        self._out = cp.empty(5, dtype=cp.float64)
        c = np.arange(self.roi) - (self.roi - 1) / 2
        sigma = (self.roi / 2) / _GAUSS_EDGE_FACTOR
        self._prior = cp.asarray(np.exp(-c ** 2 / (2 * sigma ** 2)))
        tiles = (self.roi + _TILE - 1) // _TILE
        self._grid = (tiles, tiles)
        assert 2 * _SCOPE_MIN_RUN - 1 <= 32

    def launch(self, roi: cp.ndarray) -> None:
        s0, s1, s2 = roi.strides
        if s1 == 3 and s2 == 1 and s0 > 0 and s0 % 3 == 0:
            src, pitch = roi, s0 // 3
        else:
            src, pitch = cp.ascontiguousarray(roi), int(roi.shape[1])
        n = np.int32(self.roi)
        _SCOPE_KERNEL(self._grid, (_TILE_THREADS,),
                      (src, self._vmask, self._hmask, self._counts, self._ticket,
                       self._prior, self._prior, self._out, n, n, np.int32(pitch),
                       np.int32(_SCOPE_KS[0]), np.int32(_SCOPE_KS[1]),
                       np.int32(_SCOPE_CONTRAST), np.int32(_SCOPE_DARK_MAX),
                       np.float64(_SCOPE_MIN_FRAC), np.float64(_SCOPE_MIN_ARM), np.float64(_SCOPE_MAX_OFFSET)))

    @property
    def masks(self) -> tuple[cp.ndarray, cp.ndarray]:
        return self._vmask, self._hmask

    def process_roi(self, roi: cp.ndarray):
        self.launch(roi)
        cx, cy, fx, fy, found = self._out.get()
        return (cx, cy) if found else None, (fx, fy)

    def _crop(self, rgb_frame_gpu: cp.ndarray) -> cp.ndarray:
        return rgb_frame_gpu[self._y0:self._y0 + self.roi, self._x0:self._x0 + self.roi]

    def _row(self, cx, cy, found) -> np.ndarray:
        if not found:
            return np.empty((0, 6), dtype=np.float32)
        return _box_row(cx + self._x0, cy + self._y0, self.crosshair_cls_id)

    def begin(self, rgb_frame_gpu: cp.ndarray, ready: cp.cuda.Event) -> None:
        if getattr(self, "_stream", None) is None:
            self._stream = cp.cuda.Stream(non_blocking=True)
        self._stream.wait_event(ready)
        with self._stream:
            self.launch(self._crop(rgb_frame_gpu))

    def finish(self) -> np.ndarray:
        with self._stream:
            cx, cy, _, _, found = self._out.get()
        return self._row(cx, cy, found)

    def detect(self, rgb_frame_gpu: cp.ndarray) -> np.ndarray:
        pt, _ = self.process_roi(self._crop(rgb_frame_gpu))
        return self._row(*(pt or (0.0, 0.0)), pt is not None)



def _box_row(cx: float, cy: float, cls_id: int) -> np.ndarray:
    half = _HSV_BOX_SIZE / 2
    return np.array([[cx - half, cy - half, cx + half, cy + half, 1.0, float(cls_id)]], dtype=np.float32)


# runs scope and red_dot (heuristic_spam) every frame on two streams; a found scope cross wins
class ScopeRedDotDetector:

    def __init__(self, crosshair_cls_id: int, frame_hw: tuple[int, int],
                 center_crop_hw: tuple[int, int] | None = None):
        self.crosshair_cls_id = int(crosshair_cls_id)
        self.scope = ScopeCrosshairDetector(crosshair_cls_id, frame_hw)
        self.red = HSVCrosshairDetector("heuristic_spam", crosshair_cls_id, frame_hw, center_crop_hw)
        # both kernels write into one buffer so a frame costs a single sync + D2H
        self._out = cp.empty(8, dtype=cp.float64)
        self.red._hs_out = self._out[:3]
        self.scope._out = self._out[3:]
        self._s_red = cp.cuda.Stream(non_blocking=True)
        self._s_scope = cp.cuda.Stream(non_blocking=True)

    def begin(self, rgb_frame_gpu: cp.ndarray, ready: cp.cuda.Event) -> None:
        self._s_red.wait_event(ready)
        self._s_scope.wait_event(ready)
        with self._s_red:
            self.red._launch_pipeline(self.red._crop(rgb_frame_gpu))
        with self._s_scope:
            self.scope.launch(self.scope._crop(rgb_frame_gpu))

    def finish(self) -> np.ndarray:
        red, scope = self.red, self.scope
        self._s_red.wait_event(self._s_scope.record())
        with self._s_red:
            wsum, wy, wx, cx, cy, _, _, found = self._out.get()
        if found:
            return scope._row(cx, cy, found)
        if wsum > 0.0:
            return _box_row((wx / wsum) * red._hs_stride_x + red._x0,
                            (wy / wsum) * red._hs_stride_y + red._y0, self.crosshair_cls_id)
        return np.empty((0, 6), dtype=np.float32)

    def detect(self, rgb_frame_gpu: cp.ndarray) -> np.ndarray:
        self.begin(rgb_frame_gpu, cp.cuda.get_current_stream().record())
        return self.finish()

import cupy as cp
import numpy as np

from .hsv_crosshair import HSVCrosshairDetector, HostResult, box_row, pitched_rgb

# all thresholds were tuned at this crop on data/scope_hsv_template_shenanigans (see scripts/eval_scope.py)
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
# shared memory, then the raw line masks for its halo rows and cols, packed one 32-bit word per
# row/col with warp ballots, so the opening is a few ANDs/ORs per word instead of a per-pixel
# gather. The last block to finish (atomic ticket) runs the peak/arm checks and resets the
# counters, so no second launch or device-wide barrier is needed.
# The opening matches cv2 (erode then dilate with a 1xR kernel, anchor R/2, erode border = 1,
# dilate border = 0). Gray uses BGR2GRAY's fixed-point formula; cv2's SIMD path rounds a few
# pixels (~0.25%) one level differently, so masks can differ from the cv2 prototype by a pixel.
_SCOPE_SRC = r"""
#define TILE %(tile)d
#define KMAX %(kmax)d
#define RUN %(run)d
#define RA (RUN / 2)
#define RB (RUN - 1 - RA)
#define VHALO_LO (2 * RA)
#define VHALO_HI (2 * RB)
#define GLO (KMAX > VHALO_LO ? KMAX : VHALO_LO)
#define GHI (KMAX > VHALO_HI ? KMAX : VHALO_HI)
#define GH (TILE + GLO + GHI)
#define GOFF GLO
#define RH (TILE + VHALO_LO + VHALO_HI)
#define ER (TILE + RUN - 1)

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
    __shared__ unsigned int wv[RH], wh[RH], ev[ER], eh[ER], ov[TILE], oh[TILE];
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
    __syncthreads();


    // warp w packs halo rows (vertical lines) then halo cols (horizontal lines); out-of-image = all ones
    const int lane = tid & 31, warp = tid >> 5, nw = nt >> 5;
    for (int r = warp; r < RH; r += nw) {
        int y = y0 - VHALO_LO + r;
        unsigned char f = raw_line(g, (r + GLO - VHALO_LO) * GH + lane + GLO, 1, k0, k1, contrast, dark_max);
        unsigned int w = __ballot_sync(0xffffffff, f);
        if (lane == 0) wv[r] = (y < 0 || y >= H) ? 0xffffffffu : w;
        int x = x0 - VHALO_LO + r;
        f = raw_line(g, (lane + GLO) * GH + r + GLO - VHALO_LO, GH, k0, k1, contrast, dark_max);
        w = __ballot_sync(0xffffffff, f);
        if (lane == 0) wh[r] = (x < 0 || x >= W) ? 0xffffffffu : w;
    }
    __syncthreads();
    // erosion over RUN (eroded positions outside the image are 0: dilate border)
    if (tid < 2 * ER) {
        int ax = tid >= ER, t = tid - ax * ER;
        const unsigned int* src = ax ? wh : wv;
        unsigned int e = 0xffffffffu;
        #pragma unroll
        for (int j = 0; j < RUN; ++j) e &= src[t + j];
        int pos = (ax ? x0 : y0) - RA + t, len = ax ? W : H;
        if (pos < 0 || pos >= len) e = 0;
        (ax ? eh : ev)[t] = e;
    }
    __syncthreads();
    if (tid < 2 * TILE) {
        int ax = tid >= TILE, p = tid - ax * TILE;
        const unsigned int* src = ax ? eh : ev;
        unsigned int o = 0;
        #pragma unroll
        for (int i = 0; i < RUN; ++i) o |= src[p + i];
        // keep only in-image bits (bit index runs along the other axis)
        int lim = ax ? H - y0 : W - x0;
        if (lim < 32) o &= (1u << max(lim, 0)) - 1u;
        int pos = (ax ? x0 : y0) + p, len = ax ? W : H;
        if (pos >= len) o = 0;
        (ax ? oh : ov)[p] = o;   // ov[row] bit=col, oh[col] bit=row
    }
    __syncthreads();
    if (tid < 2 * TILE) {
        int ax = tid >= TILE, k = tid - ax * TILE;
        const unsigned int* src = ax ? ov : oh;  // ccnt[col] from ov bits, rcnt[row] from oh bits
        int c = 0;
        #pragma unroll
        for (int i = 0; i < TILE; ++i) c += (src[i] >> k) & 1u;
        (ax ? ccnt : rcnt)[k] = c;
    }
    for (int i = tid; i < TILE * TILE; i += nt) {
        int ty = i / TILE, tx = i - ty * TILE;
        int y = y0 + ty, x = x0 + tx;
        if (y >= H || x >= W) continue;
        vmask[y * W + x] = (ov[ty] >> tx) & 1u;
        hmask[y * W + x] = (oh[tx] >> ty) & 1u;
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
    def __init__(self, crosshair_cls_id: int, frame_hw: tuple[int, int], out: cp.ndarray | None = None):
        """out: optional (5,) float64 device buffer for (cx, cy, frac_x, frac_y, found)."""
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
        self._out = cp.empty(5, dtype=cp.float64) if out is None else out
        self._result = HostResult(5)
        c = np.arange(self.roi) - (self.roi - 1) / 2
        # corner weight ~0.25 of centre: exp(-d²/2σ²) = 0.25 at d = roi/2 -> σ = (roi/2) / sqrt(2 ln 4)
        sigma = (self.roi / 2) / np.sqrt(2 * np.log(4))
        self._prior = cp.asarray(np.exp(-c ** 2 / (2 * sigma ** 2)))
        tiles = (self.roi + _TILE - 1) // _TILE
        self._grid = (tiles, tiles)
        assert _TILE == 32, "one warp ballot packs a tile row/col into a 32-bit word"
        assert 2 * _SCOPE_MIN_RUN - 1 <= 32

    def _launch_roi(self, roi: cp.ndarray) -> None:
        src, pitch = pitched_rgb(roi)
        n = np.int32(self.roi)
        _SCOPE_KERNEL(self._grid, (_TILE_THREADS,),
                      (src, self._vmask, self._hmask, self._counts, self._ticket,
                       self._prior, self._prior, self._out, n, n, np.int32(pitch),
                       np.int32(_SCOPE_KS[0]), np.int32(_SCOPE_KS[1]),
                       np.int32(_SCOPE_CONTRAST), np.int32(_SCOPE_DARK_MAX),
                       np.float64(_SCOPE_MIN_FRAC), np.float64(_SCOPE_MIN_ARM), np.float64(_SCOPE_MAX_OFFSET)))

    def launch(self, rgb_frame_gpu: cp.ndarray) -> None:
        """Queue the scope kernel on the current stream; the result lands in its out buffer."""
        self._launch_roi(self._crop(rgb_frame_gpu))

    @property
    def masks(self) -> tuple[cp.ndarray, cp.ndarray]:
        return self._vmask, self._hmask

    def process_roi(self, roi: cp.ndarray):
        self._launch_roi(roi)
        cx, cy, fx, fy, found = self._out.get()
        return (cx, cy) if found else None, (fx, fy)

    def _crop(self, rgb_frame_gpu: cp.ndarray) -> cp.ndarray:
        return rgb_frame_gpu[self._y0:self._y0 + self.roi, self._x0:self._x0 + self.roi]

    def row(self, cx, cy, found) -> np.ndarray:
        """Detection row from the kernel's (cx, cy, found), in frame coords."""
        if not found:
            return np.empty((0, 6), dtype=np.float32)
        return box_row(cx + self._x0, cy + self._y0, self.crosshair_cls_id)

    # same begin/finish contract as HSVCrosshairDetector
    def begin(self, rgb_frame_gpu: cp.ndarray) -> None:
        self.launch(rgb_frame_gpu)

    def finish(self) -> np.ndarray:
        self._result.fetch(self._out, cp.cuda.get_current_stream())
        cx, cy, _, _, found = self._result.wait()
        return self.row(cx, cy, found)

    def detect(self, rgb_frame_gpu: cp.ndarray) -> np.ndarray:
        pt, _ = self.process_roi(self._crop(rgb_frame_gpu))
        return self.row(*(pt or (0.0, 0.0)), pt is not None)


# runs scope and red_dot (heuristic_spam) every frame; a found scope cross wins
class ScopeRedDotDetector:

    def __init__(self, crosshair_cls_id: int, frame_hw: tuple[int, int],
                 center_crop_hw: tuple[int, int] | None = None):
        self.crosshair_cls_id = int(crosshair_cls_id)
        # both kernels write into one buffer so a frame costs a single copy back
        self._dev = cp.empty(8, dtype=cp.float64)
        self._result = HostResult(8)
        self.red = HSVCrosshairDetector("heuristic_spam", crosshair_cls_id, frame_hw, center_crop_hw,
                                        out=self._dev[:3])
        self.scope = ScopeCrosshairDetector(crosshair_cls_id, frame_hw, out=self._dev[3:])

    def begin(self, rgb_frame_gpu: cp.ndarray) -> None:
        self.red.launch(rgb_frame_gpu)
        self.scope.launch(rgb_frame_gpu)

    def finish(self) -> np.ndarray:
        self._result.fetch(self._dev, cp.cuda.get_current_stream())
        wsum, wy, wx, cx, cy, _, _, found = self._result.wait()
        if found:
            return self.scope.row(cx, cy, found)
        return self.red.row_from_sums(wsum, wy, wx)

    def detect(self, rgb_frame_gpu: cp.ndarray) -> np.ndarray:
        self.begin(rgb_frame_gpu)
        return self.finish()

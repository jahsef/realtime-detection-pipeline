import cupy as cp
import numpy as np

_RED_MASK_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void rgb_red_mask(const unsigned char* __restrict__ rgb,
                  unsigned char* __restrict__ mask,
                  const int n_pixels,
                  const int color_center,
                  const int color_range,
                  const int s_min,
                  const int v_min,
                  const int s_max,
                  const int v_max) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pixels) return;

    int base = i * 3;
    unsigned char r = rgb[base + 0];
    unsigned char g = rgb[base + 1];
    unsigned char b = rgb[base + 2];

    unsigned char mx = r > g ? r : g; if (b > mx) mx = b;
    unsigned char mn = r < g ? r : g; if (b < mn) mn = b;

    int v = mx;
    if (v < v_min || v > v_max) { mask[i] = 0; return; }

    int diff = mx - mn;
    int s = (mx == 0) ? 0 : (diff * 255) / mx;
    if (s < s_min || s > s_max) { mask[i] = 0; return; }
    if (diff == 0)               { mask[i] = 0; return; }

    // OpenCV hue scale: degrees / 2 -> [0, 180).
    // 30 == 60/2 (factor that absorbs the /2 into the numerator).
    int h;
    if (mx == r)       h = (30 * (g - b)) / diff;
    else if (mx == g)  h = 60 + (30 * (b - r)) / diff;
    else               h = 120 + (30 * (r - g)) / diff;
    if (h < 0) h += 180;

    int d = h - color_center;
    if (d < 0) d = -d;
    if (d > 90) d = 180 - d;
    mask[i] = (2 * d <= color_range) ? 1 : 0;
}
""", "rgb_red_mask")


def cupy_red_mask(rgb_gpu: cp.ndarray, color_center: int, color_range: int,
                  s_min: int, v_min: int,
                  s_max: int = 255, v_max: int = 255) -> cp.ndarray:
    """rgb_gpu: (B, H, W, 3) cp.uint8. Returns (B, H, W) cp.bool_.

    if batch dimension  doesnt exist, we convert input to have batch dimension , but return without a batch dimension
    
    Hue band is color_center +/- color_range/2 on OpenCV's [0, 180) scale,
    with wraparound.
    """
    is_chw = False
    if rgb_gpu.ndim == 3:
        rgb_gpu = rgb_gpu[cp.newaxis, ...]
        is_chw = True
    
    assert rgb_gpu.dtype == cp.uint8 and rgb_gpu.ndim == 4 and rgb_gpu.shape[3] == 3
    b, h, w, _ = rgb_gpu.shape
    n = b * h * w
    mask_u8 = cp.empty((b, h, w), dtype=cp.uint8)

    rgb_contig = cp.ascontiguousarray(rgb_gpu)

    threads = 256
    blocks = (n + threads - 1) // threads
    _RED_MASK_KERNEL(
        (blocks,), (threads,),
        (rgb_contig, mask_u8, np.int32(n),
         np.int32(color_center), np.int32(color_range),
         np.int32(s_min), np.int32(v_min),
         np.int32(s_max), np.int32(v_max))
    )
    
    return mask_u8.view(cp.bool_)[0, ...] if is_chw else mask_u8.view(cp.bool_)

# Hardcoded HSV thresholds tuned empirically for this game's red crosshair
# via src/hsv_testing/fart.py visual sweep.
_HSV_COLOR_CENTER = 0
_HSV_COLOR_RANGE = 10
_HSV_S_MIN = 160
_HSV_S_MAX = 255
_HSV_V_MIN = 140
_HSV_V_MAX = 255
# tracer kernel thresholds, from src/tests/optimize_tracer_hsv.py on data/*tracer_hsv.txt
_TRACER_HSV_COLOR_CENTER = 159
_TRACER_HSV_COLOR_RANGE = 42
_TRACER_HSV_S_MIN = 10
_TRACER_HSV_S_MAX = 160
_TRACER_HSV_V_MIN = 173
_TRACER_HSV_V_MAX = 255
_HSV_BOX_SIZE = 64  # synthetic detection box side, in base-region pixels
# 64x64 gives better iou for jittering crosshair detections so better tracker stickiness.

# Sigma chosen so corner weight ≈ 0.25 * center weight:
# exp(-d²/(2σ²)) = 0.25 at d = roi_half → σ = roi_half / sqrt(2*ln(4)) ≈ roi_half / 1.665
_GAUSS_EDGE_FACTOR = 1.665  # sqrt(2 * ln(4))

# heuristic_spam args.
# row-suppression: kill mask pixels where row_sum[y] > _HS_RATIO_THRESHOLD * col_sum[x],
# applied pre-opening so opening sees nametag-free input.
_HS_RATIO_THRESHOLD = 1.5


def red_mask_suppress(rgb_gpu: cp.ndarray, color_center: int, color_range: int,
                      s_min: int, v_min: int, s_max: int = 255, v_max: int = 255,
                      ratio: float = _HS_RATIO_THRESHOLD) -> cp.ndarray:
    """heuristic_spam's front end in plain cupy: the red mask with row-suppression applied,
    i.e. pixels whose row holds more than `ratio` x as many mask pixels as their column are
    dropped. The pipeline kernel does this internally; this is the readable version for
    tests and dev scripts. (H, W, 3) uint8 -> (H, W) bool."""
    m = cupy_red_mask(rgb_gpu, color_center, color_range, s_min, v_min, s_max, v_max)
    rows = m.sum(axis=1, dtype=cp.int32).astype(cp.float32)
    cols = m.sum(axis=0, dtype=cp.int32).astype(cp.float32)
    return m & ~(rows[:, None] > cp.float32(ratio) * cols[None, :])


# Whole heuristic_spam path in ONE multi-block launch: HSV mask -> row-suppress -> opening
# (erode 2x2 + dilate 3x3) -> 2x stride-2 avgpool -> gaussian-weighted centroid.
# Only (wsum, wy, wx) crosses back to the host, so the path costs one 24-byte D2H.
#
# Each block owns an HS_TD x HS_TD patch of the density grid and works backwards through the
# stencils on a shared-memory region with halo (mask rows/cols 4*Y0-5 .. 4*Y0+4*TD+2). Row
# suppression needs whole-row/col mask sums, so each block recounts the full rows and cols its
# region touches instead of waiting on a device-wide barrier (cheap at a 240x240 ROI). Block
# partial sums are reduced by the last block to finish, in block order, so the result is
# deterministic. The single-block version took ~140us on one SM.
#
# The morphology/pooling stages follow torch's exact conventions, since
# tests/unit/test_hsv_detector.py checks this against a torch reference:
#   erosion  = ZeroPad2d((1,0,1,0)) + MinPool(k=2,s=1): min over the 2x2 window
#              anchored bottom-right, out-of-range reads as 0.
#   dilation = MaxPool2d(k=3,s=1,p=1): torch pads with -inf, and the mask is
#              non-negative, so out-of-range simply doesn't participate.
#   avgpool  = AvgPool2d(k=3,s=2,p=1) with count_include_pad=True: sum of the
#              in-range neighbours divided by 9 REGARDLESS of padding.
_HS_TD = 10
_HS_THREADS = 512
_FUSED_PIPELINE_KERNEL = cp.RawKernel(r"""
#define TD %(td)d
#define MR (4 * TD + 6)
#define ER (4 * TD + 5)
#define OR (4 * TD + 3)
#define R1 (2 * TD + 1)

__device__ __forceinline__ unsigned char hsv_mask(const unsigned char* rgb, int y, int x, int pitch,
                                                  int color_center, int color_range,
                                                  int s_min, int v_min, int s_max, int v_max) {
    int base = (y * pitch + x) * 3;
    unsigned char r = rgb[base + 0];
    unsigned char g = rgb[base + 1];
    unsigned char b = rgb[base + 2];
    unsigned char mx = r > g ? r : g; if (b > mx) mx = b;
    unsigned char mn = r < g ? r : g; if (b < mn) mn = b;
    int v = mx;
    if (v < v_min || v > v_max) return 0;
    int diff = mx - mn;
    int s = (mx == 0) ? 0 : (diff * 255) / mx;
    if (s < s_min || s > s_max || diff == 0) return 0;
    int h;
    if (mx == r)       h = (30 * (g - b)) / diff;
    else if (mx == g)  h = 60 + (30 * (b - r)) / diff;
    else               h = 120 + (30 * (r - g)) / diff;
    if (h < 0) h += 180;
    int d = h - color_center;
    if (d < 0) d = -d;
    if (d > 90) d = 180 - d;
    return (2 * d <= color_range) ? 1 : 0;
}

extern "C" __global__
void hsv_crosshair_pipeline(const unsigned char* __restrict__ rgb,
                            const float* __restrict__ weights,
                            double* __restrict__ partials,
                            unsigned int* __restrict__ ticket,
                            double* __restrict__ out,
                            const int H, const int W,
                            const int H1, const int W1,
                            const int H2, const int W2,
                            const int pitch,
                            const int color_center, const int color_range,
                            const int s_min, const int v_min, const int s_max, const int v_max,
                            const float ratio) {
    __shared__ int rs[MR], cs[MR];
    __shared__ unsigned char m[MR * MR];
    __shared__ unsigned char e[ER * ER];
    __shared__ unsigned char o[OR * OR];
    __shared__ float d1[R1 * R1];
    __shared__ double warp_acc[3 * 32];
    __shared__ bool is_last;

    const int tid = threadIdx.x, nt = blockDim.x;
    const int Y0 = blockIdx.y * TD, X0 = blockIdx.x * TD;
    const int my0 = 4 * Y0 - 5, mx0 = 4 * X0 - 5;   // mask region origin
    const int ey0 = my0 + 1, ex0 = mx0 + 1;         // eroded
    const int oy0 = my0 + 2, ox0 = mx0 + 2;         // opened
    const int r1y0 = 2 * Y0 - 1, r1x0 = 2 * X0 - 1; // d1

    for (int i = tid; i < MR; i += nt) { rs[i] = 0; cs[i] = 0; }
    __syncthreads();

    // full-line mask sums for the rows/cols this region touches
    for (int i = tid; i < MR * W; i += nt) {
        int r = i / W, x = i - r * W, y = my0 + r;
        if (y >= 0 && y < H && hsv_mask(rgb, y, x, pitch, color_center, color_range, s_min, v_min, s_max, v_max))
            atomicAdd(&rs[r], 1);
    }
    for (int i = tid; i < MR * H; i += nt) {
        int c = i / H, y = i - c * H, x = mx0 + c;
        if (x >= 0 && x < W && hsv_mask(rgb, y, x, pitch, color_center, color_range, s_min, v_min, s_max, v_max))
            atomicAdd(&cs[c], 1);
    }
    __syncthreads();

    // suppressed mask over the region; out of image = 0
    for (int i = tid; i < MR * MR; i += nt) {
        int r = i / MR, c = i - r * MR, y = my0 + r, x = mx0 + c;
        unsigned char v = 0;
        if (y >= 0 && y < H && x >= 0 && x < W) {
            v = hsv_mask(rgb, y, x, pitch, color_center, color_range, s_min, v_min, s_max, v_max);
            if (v && (float)rs[r] > ratio * (float)cs[c]) v = 0;
        }
        m[i] = v;
    }
    __syncthreads();

    // erosion, 2x2 anchored bottom-right, zero-padded at y == 0 / x == 0; out of image = 0
    for (int i = tid; i < ER * ER; i += nt) {
        int r = i / ER, c = i - r * ER, y = ey0 + r, x = ex0 + c;
        unsigned char v = 0;
        if (y >= 1 && y < H && x >= 1 && x < W) {
            int mi = (r + 1) * MR + (c + 1);
            v = m[mi] && m[mi - 1] && m[mi - MR] && m[mi - MR - 1];
        }
        e[i] = v;
    }
    __syncthreads();

    // dilation, 3x3; out-of-range eroded entries are 0 so they never contribute
    for (int i = tid; i < OR * OR; i += nt) {
        int r = i / OR, c = i - r * OR, y = oy0 + r, x = ox0 + c;
        unsigned char v = 0;
        if (y >= 0 && y < H && x >= 0 && x < W) {
            for (int dy = 0; dy < 3 && !v; ++dy)
                for (int dx = 0; dx < 3; ++dx)
                    if (e[(r + dy) * ER + (c + dx)]) { v = 1; break; }
        }
        o[i] = v;
    }
    __syncthreads();

    // avgpool k=3 s=2 p=1 -> d1
    for (int i = tid; i < R1 * R1; i += nt) {
        int r = i / R1, c = i - r * R1, oy = r1y0 + r, ox = r1x0 + c;
        float v = 0.0f;
        if (oy >= 0 && oy < H1 && ox >= 0 && ox < W1) {
            int acc = 0;
            for (int ky = 0; ky < 3; ++ky) {
                int yy = oy * 2 - 1 + ky;
                if (yy < 0 || yy >= H) continue;
                for (int kx = 0; kx < 3; ++kx) {
                    int xx = ox * 2 - 1 + kx;
                    if (xx < 0 || xx >= W) continue;
                    acc += o[(yy - oy0) * OR + (xx - ox0)];
                }
            }
            v = (float)acc / 9.0f;
        }
        d1[i] = v;
    }
    __syncthreads();

    // avgpool again -> d2, weighted by the gaussian, summed into this block's partials
    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
    for (int i = tid; i < TD * TD; i += nt) {
        int ty = i / TD, tx = i - ty * TD, y = Y0 + ty, x = X0 + tx;
        if (y >= H2 || x >= W2) continue;
        float acc = 0.0f;
        for (int ky = 0; ky < 3; ++ky) {
            int yy = y * 2 - 1 + ky;
            if (yy < 0 || yy >= H1) continue;
            for (int kx = 0; kx < 3; ++kx) {
                int xx = x * 2 - 1 + kx;
                if (xx < 0 || xx >= W1) continue;
                acc += d1[(yy - r1y0) * R1 + (xx - r1x0)];
            }
        }
        double v = (double)weights[y * W2 + x] * (double)(acc / 9.0f);
        a0 += v;
        a1 += v * (double)y;
        a2 += v * (double)x;
    }
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffff, a0, off);
        a1 += __shfl_down_sync(0xffffffff, a1, off);
        a2 += __shfl_down_sync(0xffffffff, a2, off);
    }
    int warp = tid >> 5, lane = tid & 31, nwarps = nt >> 5;
    if (lane == 0) { warp_acc[warp] = a0; warp_acc[32 + warp] = a1; warp_acc[64 + warp] = a2; }
    __syncthreads();

    const int nblocks = gridDim.x * gridDim.y, bid = blockIdx.y * gridDim.x + blockIdx.x;
    if (tid == 0) {
        double b0 = 0.0, b1 = 0.0, b2 = 0.0;
        for (int w = 0; w < nwarps; ++w) { b0 += warp_acc[w]; b1 += warp_acc[32 + w]; b2 += warp_acc[64 + w]; }
        partials[bid * 3] = b0; partials[bid * 3 + 1] = b1; partials[bid * 3 + 2] = b2;
        __threadfence();
        is_last = atomicAdd(ticket, 1) == nblocks - 1;
    }
    __syncthreads();
    if (!is_last || tid != 0) return;
    __threadfence();
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int b = 0; b < nblocks; ++b) {
        s0 += __ldcg(partials + b * 3); s1 += __ldcg(partials + b * 3 + 1); s2 += __ldcg(partials + b * 3 + 2);
    }
    out[0] = s0; out[1] = s1; out[2] = s2;
    *ticket = 0;
}
""" % {"td": _HS_TD}, "hsv_crosshair_pipeline")



# Same chain as _FUSED_PIPELINE_KERNEL, but the HSV mask and the full row/col sums are computed
# once grid-wide (every pixel evaluated once) and shared through a cooperative grid.sync(),
# instead of every block recounting the 46 full rows and cols its region touches. Still one
# launch and one 24-byte result; ~3.5x faster at a 240x240 ROI. A cooperative grid must be
# co-resident (68 blocks of 512 on a 2060S), so ROIs over ~320 px fall back to the original.
_COOP_SRC = _FUSED_PIPELINE_KERNEL.code
_COOP_SRC = (r"""
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
""" + _COOP_SRC[:_COOP_SRC.index('extern "C"')] + r"""
extern "C" __global__
void hsv_crosshair_pipeline_coop(const unsigned char* __restrict__ rgb,
                            const float* __restrict__ weights,
                            double* __restrict__ partials,
                            unsigned int* __restrict__ ticket,
                            double* __restrict__ out,
                            unsigned char* __restrict__ gmask,
                            int* __restrict__ grs, int* __restrict__ gcs,
                            const int H, const int W,
                            const int H1, const int W1,
                            const int H2, const int W2,
                            const int pitch,
                            const int color_center, const int color_range,
                            const int s_min, const int v_min, const int s_max, const int v_max,
                            const float ratio) {
    __shared__ int rs[MR], cs[MR];
    __shared__ unsigned char m[MR * MR];
    __shared__ unsigned char e[ER * ER];
    __shared__ unsigned char o[OR * OR];
    __shared__ float d1[R1 * R1];
    __shared__ double warp_acc[3 * 32];
    __shared__ bool is_last;

    const int tid = threadIdx.x, nt = blockDim.x;
    const int Y0 = blockIdx.y * TD, X0 = blockIdx.x * TD;
    const int my0 = 4 * Y0 - 5, mx0 = 4 * X0 - 5;
    const int ey0 = my0 + 1, ex0 = mx0 + 1;
    const int oy0 = my0 + 2, ox0 = mx0 + 2;
    const int r1y0 = 2 * Y0 - 1, r1x0 = 2 * X0 - 1;
    const int nblocks = gridDim.x * gridDim.y, bid = blockIdx.y * gridDim.x + blockIdx.x;

    // phase 1: every pixel once, grid-wide
    const int n = H * W;
    for (int i = bid * nt + tid; i < n; i += nblocks * nt) {
        int y = i / W, x = i - y * W;
        unsigned char v = hsv_mask(rgb, y, x, pitch, color_center, color_range, s_min, v_min, s_max, v_max);
        gmask[i] = v;
        if (v) { atomicAdd(&grs[y], 1); atomicAdd(&gcs[x], 1); }
    }
    cg::this_grid().sync();

    for (int i = tid; i < MR; i += nt) {
        int y = my0 + i, x = mx0 + i;
        rs[i] = (y >= 0 && y < H) ? __ldcg(grs + y) : 0;
        cs[i] = (x >= 0 && x < W) ? __ldcg(gcs + x) : 0;
    }
    __syncthreads();

    for (int i = tid; i < MR * MR; i += nt) {
        int r = i / MR, c = i - r * MR, y = my0 + r, x = mx0 + c;
        unsigned char v = 0;
        if (y >= 0 && y < H && x >= 0 && x < W) {
            v = __ldcg(gmask + y * W + x);
            if (v && (float)rs[r] > ratio * (float)cs[c]) v = 0;
        }
        m[i] = v;
    }
    __syncthreads();

""" + _COOP_SRC[_COOP_SRC.index("    // erosion, 2x2"):].replace(
    "    if (!is_last || tid != 0) return;",
    "    if (!is_last) return;\n    for (int i = tid; i < H; i += nt) grs[i] = 0;\n"
    "    for (int i = tid; i < W; i += nt) gcs[i] = 0;\n    if (tid != 0) return;"))
_COOP_SRC = _COOP_SRC.replace(
    "    const int nblocks = gridDim.x * gridDim.y, bid = blockIdx.y * gridDim.x + blockIdx.x;\n    if (tid == 0)",
    "    if (tid == 0)")
assert "grs[i] = 0" in _COOP_SRC and _COOP_SRC.count("const int nblocks") == 1
_COOP_PIPELINE_KERNEL = cp.RawKernel(_COOP_SRC, "hsv_crosshair_pipeline_coop",
                                     enable_cooperative_groups=True)


def pitched_rgb(roi: cp.ndarray) -> tuple[cp.ndarray, int]:
    """(src, pitch_px) for kernels that index pixels as (y * pitch + x) * 3. A row/col slice
    of a contiguous RGB frame is read in place; any other layout (an RGBA[:, :, :3] view, a
    channel flip) costs one ascontiguousarray copy."""
    s0, s1, s2 = roi.strides
    if s1 == 3 and s2 == 1 and s0 > 0 and s0 % 3 == 0:
        return roi, s0 // 3
    return cp.ascontiguousarray(roi), int(roi.shape[1])


def box_row(cx: float, cy: float, cls_id: int) -> np.ndarray:
    """(1, 6) [x1, y1, x2, y2, conf, cls] detection row, a _HSV_BOX_SIZE box centred on (cx, cy)."""
    half = _HSV_BOX_SIZE / 2
    return np.array([[cx - half, cy - half, cx + half, cy + half, 1.0, float(cls_id)]], dtype=np.float32)


class HostResult:
    """A small float64 device result copied back into pinned memory. fetch() queues the copy
    behind the kernels on `stream` and records an event; wait() blocks on that event alone.
    A pageable .get() syncs the whole stream and stages the copy, ~25 us more per frame."""

    def __init__(self, n: int):
        self._mem = cp.cuda.alloc_pinned_memory(8 * n)
        self.host = np.frombuffer(self._mem, dtype=np.float64, count=n)
        self._done = cp.cuda.Event(block=False, disable_timing=True)

    def fetch(self, dev: cp.ndarray, stream: cp.cuda.Stream) -> None:
        cp.cuda.runtime.memcpyAsync(self.host.ctypes.data, dev.data.ptr, dev.nbytes,
                                    cp.cuda.runtime.memcpyDeviceToHost, stream.ptr)
        self._done.record(stream)

    def wait(self) -> np.ndarray:
        self._done.synchronize()
        return self.host


# croshair rgba(222, 40, 14) -> 8, 0.94, 0.87
# names(1)    rgba(184, 75, 65) -> 5, 0.65, 0.72
# names(2)    rgba(208, 84, 73) -> 5, 0.65, 0.82
class HSVCrosshairDetector:
    """
    Red-crosshair detector backed by the fused HSV kernel + a configurable
    voting scheme. Owns any pre-allocated buffers the chosen scheme needs so
    the hot path never allocates.

    RED CROSSHAIRS ONLY. Other colors / shapes are not supported yet --
    intentionally narrow because the only thing we need from this path right
    now is locating the game's red reticle. Generalize the kernel rather than
    special-casing here if you want green/blue/cyan later.

    Voting schemes:
      "simple":          plain mean of mask-true coords. cheapest, can drift if
                         a few stray red pixels exist outside the actual crosshair.
      "weighted_center": Gaussian-center-weighted mean. center pixels pull harder
                         than edge pixels (corner weight ≈ 0.25 * center). cheap,
                         robust to peripheral red, slight bias toward ROI center.
      "connected":       largest connected red component centroid. most robust
                         (e.g. survives red enemy uniforms leaking into ROI), but
                         pays for cupyx.scipy.ndimage.label which is the slowest path.
      "heuristic_spam":  mask + row-suppression + morphological opening + density
                         downsample (2x stride-2 avgpools) + weighted_center on the
                         density output (coarse), all in ONE kernel launch ending in a
                         single 24-byte D2H — see _FUSED_PIPELINE_KERNEL. small FPs
                         (nametags, tracers, random red gear) get smoothed into
                         near-zero density by downsampling, while the reticle's
                         concentrated mass dominates. bench_fine_vs_coarse_fp.py shows
                         ~40% lower centroid error vs running weighted_center directly
                         on the opened mask in FP-heavy scenes. uses its own buffers at
                         density resolution — distinct from "weighted_center" scheme's
                         full-resolution buffers.
    """

    VOTING_SCHEMES = ("simple", "weighted_center", "connected", "heuristic_spam")
    KERNELS = ("red_dot", "tracer")

    def __init__(
        self,
        voting_scheme: str,
        crosshair_cls_id: int,
        frame_hw: tuple[int, int],
        center_crop_hw: tuple[int, int] | None = None,
        kernel: str = "red_dot",
        out: cp.ndarray | None = None,
    ):
        """out: optional (3,) float64 device buffer for heuristic_spam's (wsum, wy, wx), so a
        caller running several kernels can read every result back in one copy."""
        if voting_scheme not in self.VOTING_SCHEMES:
            raise ValueError(
                f"Invalid voting_scheme: {voting_scheme!r}. Must be one of {list(self.VOTING_SCHEMES)}."
            )
        if kernel not in self.KERNELS:
            raise ValueError(f"Invalid kernel: {kernel!r}. Must be one of {list(self.KERNELS)}.")
        # heuristic_spam's row-suppression + opening erase thin tracer streaks
        if kernel == "tracer" and voting_scheme == "heuristic_spam":
            raise ValueError("kernel 'tracer' is incompatible with voting_scheme 'heuristic_spam'.")
        self.tracer_mode = kernel == "tracer"
        if self.tracer_mode:
            self._hsv = (_TRACER_HSV_COLOR_CENTER, _TRACER_HSV_COLOR_RANGE,
                         _TRACER_HSV_S_MIN, _TRACER_HSV_V_MIN, _TRACER_HSV_S_MAX, _TRACER_HSV_V_MAX)
        else:
            self._hsv = (_HSV_COLOR_CENTER, _HSV_COLOR_RANGE,
                         _HSV_S_MIN, _HSV_V_MIN, _HSV_S_MAX, _HSV_V_MAX)
        self.voting_scheme = voting_scheme
        self.crosshair_cls_id = int(crosshair_cls_id)
        self.frame_h, self.frame_w = int(frame_hw[0]), int(frame_hw[1])
        self.center_crop_hw = (int(center_crop_hw[0]), int(center_crop_hw[1])) if center_crop_hw else None

        # ROI shape (post crop) determines any per-shape buffer sizes.
        self.roi_h, self.roi_w = self.center_crop_hw if self.center_crop_hw else (self.frame_h, self.frame_w)

        # Cache of crop origin so detect() doesn't recompute it every frame.
        if self.center_crop_hw:
            self._y0 = (self.frame_h - self.roi_h) // 2
            self._x0 = (self.frame_w - self.roi_w) // 2
        else:
            self._y0 = 0
            self._x0 = 0

        # Bind the chosen scheme directly so detect() doesn't dispatch on a string each
        # frame. Every _process_* takes the RGB ROI and returns (cy, cx) in ROI-local
        # coords or None — heuristic_spam fuses masking into its own kernel, the other
        # schemes wrap cupy_red_mask + their vote.
        process_fn_map = {
            "simple": self._process_simple,
            "weighted_center": self._process_weighted_center,
            "connected": self._process_connected,
            "heuristic_spam": self._process_heuristic_spam,
        }
        self._process = process_fn_map[voting_scheme]

        # Scheme-specific buffer init. heuristic_spam runs weighted_center at the
        # density-output resolution (coarse), so it owns its own buffers separately.
        if voting_scheme == "weighted_center":
            self._w_ys, self._w_xs, self._w_weights, self._w_wm = (
                self._make_wc_buffers(self.roi_h, self.roi_w)
            )
        if voting_scheme == "heuristic_spam":
            self._init_heuristic_spam_buffers(out)
        if self.tracer_mode:
            # top row / left col stay False: zero padding of the 2x2 erosion
            self._erode_buf = cp.zeros((self.roi_h, self.roi_w), dtype=cp.bool_)

    # --- buffer init ----------------------------------------------------------

    def _make_wc_buffers(self, h: int, w: int):
        """Build Gaussian weighted-center buffers at (h, w). Returns
        (ys, xs, weights, wm). Used by both 'weighted_center' (full-res) and
        'heuristic_spam' (density-res) schemes."""
        ys = cp.arange(h, dtype=cp.float32).reshape(h, 1)
        xs = cp.arange(w, dtype=cp.float32).reshape(1, w)
        cy = (h - 1) * 0.5
        cx = (w - 1) * 0.5
        sigma_y = (h * 0.5) / _GAUSS_EDGE_FACTOR
        sigma_x = (w * 0.5) / _GAUSS_EDGE_FACTOR
        weights = cp.exp(
            -(((ys - cy) ** 2) / (2.0 * sigma_y * sigma_y)
              + ((xs - cx) ** 2) / (2.0 * sigma_x * sigma_x))
        ).astype(cp.float32)
        wm = cp.empty((h, w), dtype=cp.float32)  # scratch for weights*mask
        return ys, xs, weights, wm

    @staticmethod
    def _avgpool_out(n: int) -> int:
        """Output length of AvgPool2d(kernel_size=3, stride=2, padding=1)."""
        return (n + 2 * 1 - 3) // 2 + 1

    def _init_heuristic_spam_buffers(self, out):
        # density resolution after the two stride-2 avgpools (4x downsample).
        h1, w1 = self._avgpool_out(self.roi_h), self._avgpool_out(self.roi_w)
        self._hs_h1, self._hs_w1 = h1, w1
        self._hs_dh, self._hs_dw = self._avgpool_out(h1), self._avgpool_out(w1)
        # corner-aligned stride for mapping density-coords back to roi-pixel-coords.
        self._hs_stride_y = self.roi_h / self._hs_dh
        self._hs_stride_x = self.roi_w / self._hs_dw
        # gaussian weights at density resolution, for the kernel's weighted centroid
        self._hs_weights = cp.ascontiguousarray(self._make_wc_buffers(self._hs_dh, self._hs_dw)[2])

        tiles_y = (self._hs_dh + _HS_TD - 1) // _HS_TD
        tiles_x = (self._hs_dw + _HS_TD - 1) // _HS_TD
        self._hs_grid = (tiles_x, tiles_y)
        self._hs_partials = cp.empty(tiles_x * tiles_y * 3, dtype=cp.float64)
        # zeroed once here; the kernel's last block resets it after each launch
        self._hs_ticket = cp.zeros(1, dtype=cp.uint32)
        # (weighted mass, weighted sum of y, weighted sum of x) — the only thing that
        # crosses back to the host, in one 24-byte copy.
        self._hs_out = cp.empty(3, dtype=cp.float64) if out is None else out
        self._result = HostResult(3)
        # cooperative kernel scratch: the ROI mask and its row/col counts (re-zeroed by the kernel)
        self._g_mask = cp.empty(self.roi_h * self.roi_w, dtype=cp.uint8)
        self._g_rs = cp.zeros(self.roi_h, dtype=cp.int32)
        self._g_cs = cp.zeros(self.roi_w, dtype=cp.int32)
        self._coop = True
        try:  # also compiles it up front instead of on the first frame
            self._launch_roi(cp.zeros((self.roi_h, self.roi_w, 3), dtype=cp.uint8))
            cp.cuda.get_current_stream().synchronize()
        except ValueError:  # grid too big to be co-resident on this GPU
            self._coop = False

    # --- per-scheme processing (RGB ROI in, ROI-local (cy, cx) or None out) ----

    def _red_mask(self, roi: cp.ndarray) -> cp.ndarray:
        c, r, s_min, v_min, s_max, v_max = self._hsv
        mask = cupy_red_mask(roi, color_center=c, color_range=r,
                             s_min=s_min, s_max=s_max, v_min=v_min, v_max=v_max)
        return self._erode_2x2(mask) if self.tracer_mode else mask

    # far tracers render ~1px thin and get eroded away; close ones are thicker and survive
    def _erode_2x2(self, m: cp.ndarray) -> cp.ndarray:
        e = self._erode_buf[1:, 1:]
        cp.logical_and(m[1:, 1:], m[:-1, 1:], out=e)
        cp.logical_and(e, m[1:, :-1], out=e)
        cp.logical_and(e, m[:-1, :-1], out=e)
        return self._erode_buf

    def _process_simple(self, roi: cp.ndarray):
        return self._vote_simple(self._red_mask(roi))

    def _process_weighted_center(self, roi: cp.ndarray):
        return self._vote_weighted_center(self._red_mask(roi))

    def _process_connected(self, roi: cp.ndarray):
        return self._vote_connected(self._red_mask(roi))

    def _process_heuristic_spam(self, roi: cp.ndarray):
        """Whole chain in one launch (see _FUSED_PIPELINE_KERNEL): mask + row-suppress
        -> opening -> density downsample -> gaussian-weighted centroid. Density
        downsampling smooths small FPs into near-zero contribution. The kernel returns
        weighted sums; the centroid divide happens host-side on 3 scalars."""
        self._launch_roi(roi)
        self._result.fetch(self._hs_out, cp.cuda.get_current_stream())
        return self._centroid(*self._result.wait())  # the single host sync of the whole path

    def _centroid(self, wsum, wy, wx):
        if wsum <= 0.0:
            return None
        return (wy / wsum) * self._hs_stride_y, (wx / wsum) * self._hs_stride_x

    def launch(self, rgb_frame_gpu: cp.ndarray) -> None:
        """Queue the heuristic_spam pipeline on the current stream; the sums land in its out buffer."""
        self._launch_roi(self._crop(rgb_frame_gpu))

    def row_from_sums(self, wsum, wy, wx) -> np.ndarray:
        """Detection row from the kernel's (wsum, wy, wx), empty if nothing red survived."""
        return self._row(self._centroid(wsum, wy, wx))

    def _launch_roi(self, roi: cp.ndarray) -> None:
        src, pitch = pitched_rgb(roi)
        dims = (np.int32(self.roi_h), np.int32(self.roi_w),
                np.int32(self._hs_h1), np.int32(self._hs_w1),
                np.int32(self._hs_dh), np.int32(self._hs_dw),
                np.int32(pitch), *(np.int32(x) for x in self._hsv),
                np.float32(_HS_RATIO_THRESHOLD))
        if self._coop:
            _COOP_PIPELINE_KERNEL(
                self._hs_grid, (_HS_THREADS,),
                (src, self._hs_weights, self._hs_partials, self._hs_ticket, self._hs_out,
                 self._g_mask, self._g_rs, self._g_cs, *dims))
        else:
            _FUSED_PIPELINE_KERNEL(
                self._hs_grid, (_HS_THREADS,),
                (src, self._hs_weights, self._hs_partials, self._hs_ticket, self._hs_out, *dims))

    # --- voting ---------------------------------------------------------------

    def _vote_simple(self, mask: cp.ndarray):
        ys, xs = cp.where(mask)
        if ys.size == 0:
            return None
        return float(ys.mean()), float(xs.mean())

    def _weighted_center_inner(self, mask: cp.ndarray, ys: cp.ndarray, xs: cp.ndarray,
                               weights: cp.ndarray, wm: cp.ndarray):
        """Gaussian-weighted center over `mask` using precomputed buffers. Mask shape
        must match the buffers' shape. Reused at both full-res and density-res."""
        cp.multiply(weights, mask, out=wm)  # mask broadcasts bool->0/1
        total = float(wm.sum())
        if total <= 0.0:
            return None
        cy = float((wm * ys).sum()) / total
        cx = float((wm * xs).sum()) / total
        return cy, cx

    def _vote_weighted_center(self, mask: cp.ndarray):
        return self._weighted_center_inner(
            mask, self._w_ys, self._w_xs, self._w_weights, self._w_wm
        )

    def _vote_connected(self, mask: cp.ndarray):
        from cupyx.scipy.ndimage import label  # lazy import; only loaded if scheme used
        labels, n = label(mask)
        if n == 0:
            return None
        counts = cp.bincount(labels.ravel())
        counts[0] = 0  # background
        largest = int(cp.argmax(counts))
        ys, xs = cp.where(labels == largest)
        if ys.size == 0:
            return None
        return float(ys.mean()), float(xs.mean())

    # --- public entry point ---------------------------------------------------

    def _crop(self, rgb_frame_gpu: cp.ndarray) -> cp.ndarray:
        if self.center_crop_hw:
            return rgb_frame_gpu[self._y0:self._y0 + self.roi_h, self._x0:self._x0 + self.roi_w]
        return rgb_frame_gpu

    # begin() queues the kernel on the caller's stream ahead of the detector; finish() copies the
    # result back once the detector has synced, so it waits on nothing. Measured on the
    # kwingrab path (RTX 2060 SUPER):
    #   - on a side stream concurrent with the engine it saved nothing (the engine fills the GPU)
    #     and stalled ~1% of engine passes by ~2.5 ms
    #   - a D2H copy queued before the detector's sync cost ~220 us of frame time, after it ~nothing
    # Only heuristic_spam is single-launch; the other schemes just run detect() in finish().
    def begin(self, rgb_frame_gpu: cp.ndarray) -> None:
        if self.voting_scheme != "heuristic_spam":
            self._pending_frame = rgb_frame_gpu
            return
        self._pending_frame = None
        self.launch(rgb_frame_gpu)

    def finish(self) -> np.ndarray:
        if self._pending_frame is not None:
            frame, self._pending_frame = self._pending_frame, None
            return self.detect(frame)
        self._result.fetch(self._hs_out, cp.cuda.get_current_stream())
        return self.row_from_sums(*self._result.wait())

    def detect(self, rgb_frame_gpu: cp.ndarray) -> np.ndarray:
        """
        rgb_frame_gpu: (H, W, 3) cp.uint8 RGB (raw frame from betterercam),
            shape must match `frame_hw` from __init__.

        Returns (1, 6) np.float32 [x1, y1, x2, y2, conf, cls] in base-region xyxy
        coords if a centroid is found, else (0, 6) empty array.
        """
        return self._row(self._process(self._crop(rgb_frame_gpu)))

    def _row(self, vote) -> np.ndarray:
        if vote is None:
            return np.empty((0, 6), dtype=np.float32)

        cy_local, cx_local = vote
        return box_row(cx_local + self._x0, cy_local + self._y0, self.crosshair_cls_id)

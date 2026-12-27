"""Post-processing for raw-head engines in two kernels and one small copy back.

decode_compact: per anchor, best class score -> threshold -> append [x1,y1,x2,y2,score,cls,anchor]
    to a compact candidate list (atomic counter).
nms_block: one 1024-thread block ranks the candidates (score desc, anchor asc, the order torch's
    masked decode + batched_nms produce), suppresses with torchvision's per-class coordinate
    offset and IoU formula in fp32, and writes the kept rows score-sorted.

Replaces yolo_decode.decode_raw + torchvision batched_nms + asnumpy, which sync the host 5-6
times per frame; this syncs once. Output is bit-identical to that path (exact score ties
included). More than CAP candidates returns None and the caller falls back to the torch path.
"""
import numpy as np
import cupy as cp
import cupyx

CAP = 1024
_DECODE = cp.RawKernel(r"""
extern "C" __global__
void decode_compact(const float* __restrict__ out, const int A, const int nc, const float thr,
                    const int cap, float* __restrict__ buf) {
    // buf[0] (as int): candidate count. rows at buf + 1 + 7*k: x1,y1,x2,y2,score,cls,anchor
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= A) return;
    float best = out[4 * A + a];
    int cls = 0;
    for (int c = 1; c < nc; ++c) {
        float v = out[(4 + c) * A + a];
        if (v > best) { best = v; cls = c; }
    }
    if (!(best > thr)) return;
    int k = atomicAdd(reinterpret_cast<int*>(buf), 1);
    if (k >= cap) return;
    float cx = out[a], cy = out[A + a], w = out[2 * A + a], h = out[3 * A + a];
    float hw = w * 0.5f, hh = h * 0.5f;   // exact, so x -/+ hw == torch's cx - w / 2
    float* r = buf + 1 + 7 * k;
    r[0] = __fsub_rn(cx, hw); r[1] = __fsub_rn(cy, hh);
    r[2] = __fadd_rn(cx, hw); r[3] = __fadd_rn(cy, hh);
    r[4] = best; r[5] = (float)cls; r[6] = (float)a;
}
""", "decode_compact")
_NMS = cp.RawKernel(r"""
#define CAP 1024
extern "C" __global__ __launch_bounds__(1024)
void nms_block(const float* __restrict__ cand, const float iou_thr, const int max_det, float* __restrict__ res) {
    // cand: [count(int), rows*7]; res: [kept(int, -1 = overflow), rows*6] score-desc
    __shared__ float bx[CAP][4];
    __shared__ float sc[CAP];
    __shared__ int order[CAP];
    __shared__ unsigned char removed[CAP];
    __shared__ float smax;
    int t = threadIdx.x;
    int n = reinterpret_cast<const int*>(cand)[0];
    if (n > CAP) { if (t == 0) reinterpret_cast<int*>(res)[0] = -1; return; }
    const float* rows = cand + 1;
    if (t == 0) smax = -__int_as_float(0x7f800000);
    __syncthreads();
    float s = 0.f, a = 0.f;
    if (t < n) {
        s = rows[7 * t + 4]; a = rows[7 * t + 6];
        float m = fmaxf(fmaxf(rows[7 * t], rows[7 * t + 1]), fmaxf(rows[7 * t + 2], rows[7 * t + 3]));
        sc[t] = m;  // temp: per-row max coord
    }
    __syncthreads();
    if (t == 0) { float m = -__int_as_float(0x7f800000); for (int k = 0; k < n; ++k) m = fmaxf(m, sc[k]); smax = m; }
    __syncthreads();
    if (t < n) {
        int r = 0;  // rank: score desc, anchor asc
        for (int k = 0; k < n; ++k) {
            float sk = rows[7 * k + 4], ak = rows[7 * k + 6];
            r += (sk > s) || (sk == s && ak < a);
        }
        float off = rows[7 * t + 5] * __fadd_rn(smax, 1.0f);
        bx[r][0] = __fadd_rn(rows[7 * t], off); bx[r][1] = __fadd_rn(rows[7 * t + 1], off);
        bx[r][2] = __fadd_rn(rows[7 * t + 2], off); bx[r][3] = __fadd_rn(rows[7 * t + 3], off);
        order[r] = t; removed[r] = 0;
    }
    __syncthreads();
    for (int i = 0; i < n; ++i) {
        if (!removed[i]) {
            int j = i + 1 + t;
            if (j < n && !removed[j]) {
                float left = fmaxf(bx[i][0], bx[j][0]), right = fminf(bx[i][2], bx[j][2]);
                float top = fmaxf(bx[i][1], bx[j][1]), bottom = fminf(bx[i][3], bx[j][3]);
                float w = fmaxf(__fsub_rn(right, left), 0.f), h = fmaxf(__fsub_rn(bottom, top), 0.f);
                float inter = __fmul_rn(w, h);
                float sa = __fmul_rn(__fsub_rn(bx[i][2], bx[i][0]), __fsub_rn(bx[i][3], bx[i][1]));
                float sb = __fmul_rn(__fsub_rn(bx[j][2], bx[j][0]), __fsub_rn(bx[j][3], bx[j][1]));
                if (__fdiv_rn(inter, __fsub_rn(__fadd_rn(sa, sb), inter)) > iou_thr) removed[j] = 1;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        int k = 0;
        for (int i = 0; i < n && k < max_det; ++i) {
            if (removed[i]) continue;
            const float* src = rows + 7 * order[i];
            float* dst = res + 1 + 6 * k;
            for (int c = 0; c < 6; ++c) dst[c] = src[c];
            ++k;
        }
        reinterpret_cast<int*>(res)[0] = k;
    }
}
""", "nms_block")


class GpuNMS:
    """Bound to one (1, 4+nc, A) float32 output buffer. K rows come back with the count in one
    copy; more kept rows than K need a second, rare copy."""

    def __init__(self, output_buffer: cp.ndarray, conf_threshold: float, iou_threshold: float,
                 max_det: int, K: int = 64):
        _, C, A = output_buffer.shape
        self.out, self.A, self.nc = output_buffer, int(A), int(C) - 4
        self.thr, self.iou, self.max_det, self.K = np.float32(conf_threshold), np.float32(iou_threshold), int(max_det), K
        self.cand = cp.zeros(1 + 7 * self.A, cp.float32)
        self.res = cp.zeros(1 + 6 * CAP, cp.float32)
        self.host = cupyx.empty_pinned(1 + 6 * CAP, np.float32)
        self.head = (1 + 6 * K) * 4

    def __call__(self) -> np.ndarray | None:
        """(M, 6) float32 [x1,y1,x2,y2,conf,cls], score-sorted; None if over CAP candidates."""
        s = cp.cuda.get_current_stream()
        rt = cp.cuda.runtime
        rt.memsetAsync(self.cand.data.ptr, 0, 4, s.ptr)
        _DECODE(((self.A + 255) // 256,), (256,),
                (self.out, np.int32(self.A), np.int32(self.nc), self.thr, np.int32(self.A), self.cand))
        _NMS((1,), (CAP,), (self.cand, self.iou, np.int32(self.max_det), self.res))
        rt.memcpyAsync(self.host.ctypes.data, self.res.data.ptr, self.head, rt.memcpyDeviceToHost, s.ptr)
        s.synchronize()
        k = int(self.host[:1].view(np.int32)[0])
        if k < 0:
            return None
        if k > self.K:
            rt.memcpyAsync(self.host.ctypes.data + self.head, self.res.data.ptr + self.head,
                           (k - self.K) * 24, rt.memcpyDeviceToHost, s.ptr)
            s.synchronize()
        return self.host[1:1 + 6 * k].reshape(k, 6).copy()

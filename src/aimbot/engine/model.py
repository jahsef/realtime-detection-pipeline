from pathlib import Path
from . import tensorrt_engine
import cupy as cp
import torch
import numpy as np

_PREPROCESS_KERNEL_CP = cp.RawKernel(r"""
extern "C" __global__
void hwc_u8_to_nchw_f32_div255(const unsigned char* __restrict__ src,
                                float* __restrict__ dst,
                                const int H, const int W,
                                const long long s0, const long long s1, const long long s2) {
    // dst layout: (1, 3, H, W) contiguous -> dst[c*H*W + y*W + x]
    // src layout: (H, W, 3) at any byte strides -> src[y*s0 + x*s1 + c*s2]. Reads the
    // capture libs' views in place: betterercam's BGRA->RGB flip (s1=4, s2=-1) and
    // kwingrab's RGBA->RGB slice (s1=4, s2=1), so neither needs a copy first.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;  // 0,1,2
    if (x >= W || y >= H) return;

    unsigned char v = src[y * s0 + x * s1 + c * s2];
    dst[c * H * W + y * W + x] = (float)v * (1.0f / 255.0f);
}
""", "hwc_u8_to_nchw_f32_div255")

# Capture and preprocess in one pass, straight off kwingrab's mapped screen texture: each thread
# reads 4 RGBA texels and writes them as 3 packed u32 of the owned RGB frame plus one float4 per
# CHW plane of the engine input. Same /255 as above, so the engine sees identical input.
_CAPTURE_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void rgba_tex_to_rgb_nchw(cudaTextureObject_t t, unsigned int* __restrict__ rgb,
                          float* __restrict__ chw, const int H, const int W) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;  // W % 4 == 0
    int hw = H * W;
    if (q * 4 >= hw) return;
    int i = q * 4, y = i / W, x = i - y * W;
    uchar4 a = tex2D<uchar4>(t, x, y), b = tex2D<uchar4>(t, x + 1, y);
    uchar4 c = tex2D<uchar4>(t, x + 2, y), d = tex2D<uchar4>(t, x + 3, y);
    unsigned int* o = rgb + q * 3;
    o[0] = a.x | (a.y << 8) | (a.z << 16) | (b.x << 24);
    o[1] = b.y | (b.z << 8) | (c.x << 16) | (c.y << 24);
    o[2] = c.z | (d.x << 8) | (d.y << 16) | (d.z << 24);
    const float k = 1.0f / 255.0f;
    *(float4*)(chw + i) = make_float4(a.x * k, b.x * k, c.x * k, d.x * k);
    *(float4*)(chw + hw + i) = make_float4(a.y * k, b.y * k, c.y * k, d.y * k);
    *(float4*)(chw + 2 * hw + i) = make_float4(a.z * k, b.z * k, c.z * k, d.z * k);
}
""", "rgba_tex_to_rgb_nchw")

class Model:
    _fused = None      # grab() decides on first use whether the camera supports it
    _ingested = None   # frame whose pixels grab() already wrote into the engine input

    def __init__(self,model_path:Path,hw_capture:tuple[int,int],conf_threshold:float = 0.25):
        """_summary_

        Args:
            model_path (Path): path to your model lol
            hw_capture (tuple[int,int]): THIS IS ONLY USED FOR NON ENGINE MODELS, ENGINE MODELS DETERMINE IMGSZ AUTOMATICALLY BASED ON EXPORT SETTINGS
            conf_threshold (float): confidence threshold applied by either backend

        Returns:
            model object
        """
        self.model = None
        self.conf_threshold = conf_threshold
        self._load_model(model_path=model_path,hw_capture=hw_capture)

    def _load_model(self, model_path: Path, hw_capture:tuple[int,int]):
        self.model_ext = model_path.suffix
        if self.model_ext == '.engine':
            self.model = tensorrt_engine.TensorRT_Engine(engine_file_path= model_path, conf_threshold= self.conf_threshold,verbose = False)
            self.hw_capture = self.model.imgsz
            if self.model == None:
                raise Exception("tensorrt engine did not load correctly")
        elif self.model_ext == '.pt':
            from ultralytics import YOLO
            self.hw_capture = hw_capture
            self.model = YOLO(model = model_path)
        else:
            raise Exception(f'not supported file format: {self.model_ext} <- file format should be here lol')
    
    def inference(self,src:cp.ndarray) -> any:
        """
        Args:
            src (cp.ndarray): source image in CuPy array, should be hwc
        
        Returns:
            CPU numpy array of results (n,[x1,y1,x2,y2,conf,cls_id]) where n is bounding box index
            
        """
        

        if self.model_ext == '.engine':
            #Torch/CuPy/.... array of results (n,[x1,y1,x2,y2,conf,cls_id]) where n is bounding box index
            results = self.model.inference_np(self._preprocess_cp(src))
        elif self.model_ext == '.pt':
            # ultralytics returns list[Results]; .boxes.data is (n, 6) [x1,y1,x2,y2,conf,cls]
            results = self._inference_torch(self._preprocess_torch(src))[0].boxes.data.cpu().numpy()
        else:
            raise Exception('big no no happened this should never execute, model was probably not loaded correctly')
        return results

    def grab(self, camera) -> cp.ndarray | None:
        """Newest camera frame as (H, W, 3) uint8 RGB, or None if nothing new arrived.

        With a camera that can lend out its mapped frame (kwingrab's grab_into) and an engine
        taking fp32 NCHW at the frame's size, one kernel writes both an owned, contiguous RGB
        frame and the engine input, so the raw capture is never copied out and the following
        inference skips preprocessing. Anything else falls back to camera.grab().
        """
        if self._fused is None:
            engine_in = getattr(self.model, 'input_buffer', None)
            h, w = getattr(camera, 'height', 0), getattr(camera, 'width', 0)
            self._fused = (hasattr(camera, 'grab_into') and getattr(camera, 'cuda', False)
                           and engine_in is not None and engine_in.dtype == cp.float32
                           and engine_in.shape == (1, 3, h, w) and w % 4 == 0)
            if self._fused:
                # two, so the previous frame stays valid for whoever still holds it
                self._frames = [cp.empty((h, w, 3), dtype=cp.uint8) for _ in range(2)]
                self._fi = 0
        if not self._fused:
            return camera.grab()
        out = self._frames[self._fi]
        engine_in = self.model.input_buffer
        h, w = out.shape[:2]
        grid = ((h * w // 4 + 255) // 256,)
        if not camera.grab_into(lambda tex: _CAPTURE_KERNEL(
                grid, (256,), (np.uint64(tex), out, engine_in, np.int32(h), np.int32(w)))):
            return None
        self._fi ^= 1
        self._ingested = out
        return out

    def _preprocess_cp(self, frame: cp.ndarray) -> cp.ndarray:
        """frame: (H, W, 3) cp.uint8. Returns (1, 3, H, W) cp.float32."""
        if frame is self._ingested:  # grab() already wrote it into the engine input
            return self.model.input_buffer
        self._ingested = None  # the engine input is about to hold something else
        assert frame.dtype == cp.uint8 and frame.ndim == 3 and frame.shape[2] == 3
        H, W, _ = frame.shape
        engine_in = getattr(getattr(self, 'model', None), 'input_buffer', None)
        # writing straight into the engine's graph-bound input skips a 4.9 MB copy
        if engine_in is not None and engine_in.shape == (1, 3, H, W) and engine_in.dtype == cp.float32:
            out = engine_in
        else:
            out = cp.empty((1, 3, H, W), dtype=cp.float32)
        block = (32, 8, 1)
        grid = ((W + block[0] - 1) // block[0],
                (H + block[1] - 1) // block[1],
                3)
        s0, s1, s2 = (np.int64(s) for s in frame.strides)
        _PREPROCESS_KERNEL_CP(grid, block, (frame, out, np.int32(H), np.int32(W), s0, s1, s2))
        return out
    
    def _preprocess_torch(self, frame: cp.ndarray) -> torch.Tensor:
        return torch.as_tensor(self._preprocess_cp(frame))

    
    @torch.inference_mode()
    def _inference_torch(self,source:torch.Tensor) -> list:
        results = self.model(source=source,
            conf = self.conf_threshold,
            imgsz=self.hw_capture,
            verbose = False
        )

        return results

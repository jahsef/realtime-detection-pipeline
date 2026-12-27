import tensorrt as trt
import numpy as np
import cupy as cp
import cupyx
import torch

from .gpu_nms import GpuNMS
from .yolo_decode import decode_raw, nms_pack


class TensorRT_Engine:
    def __init__(self, engine_file_path: str, conf_threshold: float = 0.0, verbose: bool = False,
                 nms: bool = True, iou_threshold: float = 0.7, max_det: int = 300):
        """
        Args:
            engine_file_path: serialized .engine file.
            conf_threshold: detections must score strictly above this.
            nms: run NMS on raw-head output. Engines exported with NMS baked in are detected
                from their output shape and skip it.
            iou_threshold, max_det: external NMS settings. A baked-NMS engine's detection limit
                is its own output size, whatever max_det says.
        """
        self.TRT_LOGGER = trt.Logger(trt.Logger.VERBOSE) if verbose else trt.Logger(trt.Logger.INFO)
        self.engine = self._load_engine(engine_file_path)
        self.context = self.engine.create_execution_context()

        #find io tensors by mode, dont assume idx 0 is the input
        self.input_tensor_name = None
        self.output_tensor_name = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_tensor_name = name
            else:
                self.output_tensor_name = name

        self.output_ptr = 0
        self.conf_threshold = conf_threshold
        self.input_shape = self.engine.get_tensor_shape(self.input_tensor_name)
        self.output_shape = self.engine.get_tensor_shape(self.output_tensor_name)

        self.imgsz = self.input_shape[2:]

        self.iou_threshold = iou_threshold
        # baked NMS / end2end exports emit (B, max_det, 6) [x1,y1,x2,y2,conf,cls] rows; a raw head
        # emits (B, 4+nc, anchors), whose last dim is the anchor count (thousands), never 6.
        self.baked_nms = int(self.output_shape[2]) == 6
        self.max_det = int(self.output_shape[1]) if self.baked_nms else max_det
        # nms: should we run external NMS? user intent, but skip if it's already baked
        self.nms = nms and not self.baked_nms
        # for external NMS only: output is (B, 4+nc, anchors); derive nc once
        self.nc = int(self.output_shape[1]) - 4 if self.nms else None

        self.input_dtype = self.engine.get_tensor_dtype(self.input_tensor_name)
        self.output_dtype = self.engine.get_tensor_dtype(self.output_tensor_name)

        self._alloc_output_tensor()
        self.input_buffer = cp.empty(self.input_shape, dtype=trt.nptype(self.input_dtype))
        self._host_out = cupyx.empty_pinned(self.output_buffer.shape, dtype=self.output_buffer.dtype)
        # the kernels read a single fp32 (4+nc, anchors) image; anything else takes the torch path
        self._gpu_nms = (GpuNMS(self.output_buffer, conf_threshold, iou_threshold, self.max_det)
                         if self.nms and self.output_buffer.dtype == cp.float32 and self.output_shape[0] == 1
                         else None)
        self._graph = self._capture_graph()

    def _capture_graph(self):
        # enqueuing ~240 kernels one by one costs ~2.9 ms of host time on WDDM; a replayed graph runs in ~0.9 ms
        ctx = self.context
        ctx.set_tensor_address(self.input_tensor_name, self.input_buffer.data.ptr)
        ctx.set_tensor_address(self.output_tensor_name, self.output_ptr)
        # TRT keeps using the last enqueue stream internally; freeing it breaks execute_v2 later
        stream = self._capture_stream = cp.cuda.Stream(non_blocking=True)
        try:
            # first enqueue does lazy setup that can't be captured
            if not ctx.execute_async_v3(stream.ptr):
                raise RuntimeError("execute_async_v3 failed")
            stream.synchronize()
            stream.begin_capture()
            try:
                ok = ctx.execute_async_v3(stream.ptr)
            finally:
                graph = stream.end_capture()
            if not ok:
                raise RuntimeError("execute_async_v3 failed during capture")
            return graph
        except Exception as e:
            self.TRT_LOGGER.log(trt.Logger.WARNING, f"CUDA graph capture failed, using execute_v2: {e}")
            return None


    def _load_engine(self, engine_file_path: str) -> trt.ICudaEngine:
        with open(engine_file_path, "rb") as f:
            engine_bytes = f.read()
        runtime = trt.Runtime(self.TRT_LOGGER)
        return runtime.deserialize_cuda_engine(engine_bytes)

    def forward(self, src: cp.ndarray) -> cp.ndarray:
        """
        no post processing / nms (unless baked in)
        """
        if self._graph is None:
            self.context.execute_v2(bindings=[src.data.ptr, self.output_ptr])
            return self.output_buffer
        if src.data.ptr != self.input_buffer.data.ptr:
            self.input_buffer[...] = src
        # replayed on the caller's stream so it stays ordered after preprocessing
        self._graph.launch()
        return self.output_buffer

    def inference_np(self, src: cp.ndarray) -> np.ndarray:
        """Forward + post-processing. Returns (M, 6) np.float32 [x1,y1,x2,y2,conf,cls]."""
        self.forward(src)
        if self.nms:
            if self._gpu_nms is not None:
                dets = self._gpu_nms()
                if dets is not None:
                    return dets
            return cp.asnumpy(self._external_nms_cp())  # > gpu_nms.CAP candidates, or non-fp32 output
        # baked NMS: thresholding on the host after one small copy is ~10x cheaper than cupy's boolean mask
        out = self.output_buffer.get(out=self._host_out)
        return out[out[:, :, 4] > self.conf_threshold]

    def _external_nms_cp(self):
        """Class-aware NMS in torch, the fallback for what GpuNMS doesn't take.

        Input:  output_buffer shape (B, 4+nc, anchors), boxes in xywh (cx,cy,w,h).
        Output: (M, 6) cupy array, columns [x1, y1, x2, y2, conf, cls]; M <= max_det.
        """
        # zero-copy bridge cupy -> torch (same GPU memory)
        out_t = torch.from_dlpack(self.output_buffer)
        boxes_xyxy, scores, classes, _ = decode_raw(out_t, self.conf_threshold)
        if boxes_xyxy.numel() == 0:
            return cp.empty((0, 6), dtype=cp.float32)
        out = nms_pack(boxes_xyxy, scores, classes, self.iou_threshold, self.max_det)
        return cp.from_dlpack(out)

    def _alloc_output_tensor(self):
        self.output_buffer = cp.empty(self.output_shape, dtype=trt.nptype(self.output_dtype))
        self.output_ptr = self.output_buffer.data.ptr

    def __del__(self):
        if hasattr(self, 'context'):
            del self.context
        if hasattr(self, 'engine'):
            del self.engine

from pathlib import Path

import cupy as cp
import numpy as np

from . import model
from .hsv_crosshair import HSVCrosshairDetector
from .scope_crosshair import ScopeCrosshairDetector, ScopeRedDotDetector

# shared no-detections sentinel; callers only read it, never mutate
_EMPTY_DETS = np.empty((0, 6), dtype=np.float32)


CrosshairDetector = HSVCrosshairDetector | ScopeCrosshairDetector | ScopeRedDotDetector


def build_crosshair_detector(cfg: dict, frame_hw: tuple[int, int]) -> CrosshairDetector:
    """The crosshair detector targeting_settings.hsv_settings describes, for frames of frame_hw
    (ignores hsv_settings.enabled). Shared with scripts/view_crosshair.py."""
    ts = cfg['targeting_settings']
    hsv_cfg = ts['hsv_settings']
    kernel = hsv_cfg['crosshair_kernel']
    crop = tuple(hsv_cfg['center_crop']) if hsv_cfg['center_crop'] else None
    if kernel == "scope":
        return ScopeCrosshairDetector(ts['crosshair_cls_id'], frame_hw)
    if kernel == "scope+red_dot":
        return ScopeRedDotDetector(ts['crosshair_cls_id'], frame_hw, crop)
    return HSVCrosshairDetector(voting_scheme=hsv_cfg['voting_scheme'], crosshair_cls_id=ts['crosshair_cls_id'],
                                frame_hw=frame_hw, center_crop_hw=crop, kernel=kernel)


class DetectionPipeline:
    """
    Owns the full per-frame detection stack: the detector and the optional HSV crosshair
    detector, whose kernels are queued while the engine runs.

    `run(frame)` returns (dets_for_tracker, bypass_crosshair_rows), both (N, 6) np.float32
    [x1,y1,x2,y2,conf,cls] in capture-region xyxy coords. Caller converts the first
    array xyxy->xywh for the tracker; bypass rows stay xyxy and are injected
    post-tracker (see hsv_settings.bypass_tracker).
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg

        m = cfg['model']
        base_path = Path.cwd() / m['base_dir'] / m['base_filename']
        if not base_path.exists():
            raise FileNotFoundError(f"base model missing: {base_path}")

        pt_hw_capture = tuple(m['pt_hw_capture'])
        self.conf_threshold = m['conf_threshold']

        self.base_model = model.Model(base_path, hw_capture=pt_hw_capture, conf_threshold=self.conf_threshold)
        self.base_hw_capture = self.base_model.hw_capture

        # HSV crosshair detector (separate from main detection but lives here so the
        # pipeline owns all per-frame frame-consumers).
        self.hsv_detector = (build_crosshair_detector(cfg, self.base_hw_capture)
                             if cfg['targeting_settings']['hsv_settings']['enabled'] else None)
        # hsv rows can skip the tracker entirely (no track latency on the reticle);
        # the split happens in _apply_crosshair_routing so the loop never re-derives it.
        self.hsv_bypass_tracker = cfg['targeting_settings']['hsv_settings']['bypass_tracker']

    # --- main entry point -----------------------------------------------------

    def grab(self, camera) -> cp.ndarray | None:
        """Newest frame as (H, W, 3) uint8 RGB, or None. See Model.grab."""
        return self.base_model.grab(camera)

    def run(self, frame: cp.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """frame: (H, W, 3) uint8 RGB cupy. Returns (dets_for_tracker, bypass_crosshair_rows)."""
        if self.hsv_detector is not None:
            self.hsv_detector.begin(frame)  # its result is ready by the time the detector's is
        if self.base_model.model_ext != ".engine":
            model_dets = self.base_model.inference(src=frame)
        else:
            model_dets = self.base_model.model.inference_np(self.base_model._preprocess_cp(frame))
        return self._apply_crosshair_routing(model_dets)

    # --- crosshair routing ----------------------------------------------------

    def _apply_crosshair_routing(self, model_dets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Filter model crosshair-class dets per cfg, run the HSV detector if enabled,
        and split its row out when it should bypass the tracker.
        model_dets: (M, 6) np.float32 [x1, y1, x2, y2, conf, cls] in base-region coords.
        Returns (dets_for_tracker, bypass_crosshair_rows). Model-predicted crosshair
        rows always go through the tracker; only HSV rows can bypass.
        """
        ts = self.cfg['targeting_settings']
        crosshair_cls_id = ts['crosshair_cls_id']

        if not ts['model_predict_crosshair']:
            model_dets = model_dets[model_dets[:, 5] != crosshair_cls_id]

        bypass_rows = _EMPTY_DETS
        if self.hsv_detector is not None:
            hsv_row = self.hsv_detector.finish()
            if hsv_row.shape[0]:
                if self.hsv_bypass_tracker:
                    bypass_rows = hsv_row
                else:
                    model_dets = np.concatenate([model_dets, hsv_row], axis=0)

        return model_dets, bypass_rows

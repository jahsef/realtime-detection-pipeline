
import time
import sys
from ultralytics.utils.ops import xyxy2xywh
import numpy as np
import json
from pathlib import Path



from . import bootstrap
from .data_parsing import targetselector
from .data_parsing.aim_controller import AimController, CameraLog
from .input.user_mouse import start_user_mouse_reader
from .engine.detection_pipeline import DetectionPipeline
from .engine.tracker_adapter import crosshair_rows_to_tracked
from .gui import gui_manager
from .utils import fpstracker
from .utils.recorder import Recorder

import traceback
import argparse
from .utils.utils import log
import logging



# camera flow while recording: 16x16 tiles of 20x20 px at half resolution on the 640 capture
FLOW_DOWN = 2
FLOW_GRID = (16, 16)


def _safe_label(label: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)[:60]

class Aimbot:
    def __init__(self, config_path, record=None, record_fps=15.0, record_label=None, record_flow=True):
        """record: folder for a session recording (see utils/recorder.py), '' for the default
        datasets/recordings/<timestamp>[_<label>]/, None to not record. record_fps: capture images
        saved per second while recording, 0 for none. record_label: free text saved in meta.json
        (e.g. the gun and what was done). record_flow: also record the camera turn from the image
        (utils/camera_flow.py, ~0.6 ms per frame) for recoil analysis."""
        with open(config_path) as f:
            self.cfg = json.load(f)
        logging.basicConfig(
            level=logging.INFO,
            format='%(levelname)s: %(message)s',
            force=True
        )
        # set our app logger to the configured level (root stays INFO to suppress betterercam debug spam)
        logging.getLogger('aimbot').setLevel(logging.getLevelNamesMapping()[self.cfg['logging']['logging_level']])
        log("Aimbot: Initializing...", "INFO")
        bootstrap.validate_targeting_config(self.cfg)
        self.pipeline = DetectionPipeline(self.cfg)
        self.base_hw_capture = self.pipeline.base_hw_capture
        log("DetectionPipeline initialized", "INFO")
        self.screen_x, self.screen_y = bootstrap.get_screen_dims(self.cfg)
        self.mousemover = bootstrap.create_mousemover(self.cfg)
        self.inputdetector = bootstrap.create_inputdetector(self.cfg)
        log("input initialized", "INFO")

        gui_cfg = self.cfg['gui_settings']
        if gui_cfg['opencv_render'] or gui_cfg['dpg_overlay']:
            self.gui_manager = gui_manager.GUI_Manager(config = self.cfg,hw_capture = self.base_hw_capture)
            log("GUI_Manager initialized", "INFO")
        else:
            # None skips the per-frame render call entirely
            self.gui_manager = None
            log("GUI disabled (no renderers enabled)", "INFO")


        self.fps_tracker = fpstracker.FPSTracker()
        self.camera = bootstrap.create_camera((self.screen_x, self.screen_y), self.base_hw_capture)
        log("camera initialized", "INFO")

        self.target_selector = targetselector.TargetSelector(
            cfg=self.cfg,
            detection_window_dim=self.base_hw_capture,
            screen_hw=(self.screen_y, self.screen_x),
            fps_tracker = self.fps_tracker
        )
        log("target_selector initialized", "INFO")
        self.tracker = bootstrap.create_tracker(self.cfg, self.pipeline.base_model.model_ext)
        log("tracker initialized", "INFO")

        self._frame_count: int = 0
        self._lmb_was_down = False

        self.recorder = None
        if record is not None:
            repo = Path(__file__).resolve().parents[2]
            name = time.strftime("%Y%m%d_%H%M%S") + (f"_{_safe_label(record_label)}" if record_label else "")
            out = Path(record) if record else repo / "datasets" / "recordings" / name
            self.flow = None
            if record_flow:
                from src.aimbot.utils.camera_flow import TileFlow
                self.flow = TileFlow(tuple(self.base_hw_capture), FLOW_DOWN, FLOW_GRID)
            self.recorder = Recorder(out, meta=dict(
                cfg=self.cfg, config_path=str(config_path), label=record_label,
                screen_xy=(self.screen_x, self.screen_y), capture_hw=self.base_hw_capture,
                mouse_mover=type(self.mousemover).__name__,
                flow=None if self.flow is None else dict(down=FLOW_DOWN, grid=FLOW_GRID,
                                                          tile_hw=(self.flow.th, self.flow.tw))),
                image_fps=record_fps)
            log(f"recording to {out}", "INFO")
        self._setup_aim_controller()

    def _setup_aim_controller(self) -> None:
        """targeting_settings.aim_controller (see data_parsing/aim_controller.py), plus the two
        streams it and the recorder share: every count the bot sends (mousemover.on_emit) and the
        physical mouse (input/user_mouse.py, Linux only)."""
        ac = self.cfg['targeting_settings'].get('aim_controller', {})
        self.camera_log = self.aim_controller = self.user_mouse = None
        hand = None
        if ac.get('enabled', False):
            ts = self.target_selector
            self.camera_log, hand = CameraLog(), CameraLog()
            self.aim_controller = AimController(ac, self.camera_log, base_zoom=ts.base_zoom,
                                                ads_zoom=ts.final_zoom, hand=hand,
                                                sens=self.cfg['sensitivity_settings'])
            self.aim_controller.pending_counts = lambda: self.mousemover.pending_counts
            log("aim controller on", "INFO")

        bot_sinks, user_sinks = [], []
        if self.camera_log is not None:
            cam = self.camera_log
            bot_sinks.append(lambda dx, dy: cam.add(time.perf_counter_ns(), dx, dy))
            user_sinks += [cam.add, hand.add]
        if self.recorder is not None:
            bot_sinks.append(self.recorder.bot_counts)
            user_sinks.append(self.recorder.user_counts)
        if bot_sinks:
            self.mousemover.on_emit = bot_sinks[0] if len(bot_sinks) == 1 else (
                lambda dx, dy: [s(dx, dy) for s in bot_sinks])
        if user_sinks:
            self.user_mouse = start_user_mouse_reader(lambda t, dx, dy: [s(t, dx, dy) for s in user_sinks])
            if self.user_mouse is None and self.aim_controller is not None:
                # no hand information: hand movement then reads as target movement, which the
                # filter follows; measured ~0.4 px rms worse in scripts/sim_aim.py
                self.aim_controller.hand = None

    # --- pipeline stages ------------------------------------------------------
    # One thread, back to back. A threaded capture|detect|aim pipeline was tried and removed:
    # on Linux a grab waits for whatever inference is in flight (the GL/CUDA map blocks), so
    # it bought no fps and doubled frame age.

    def _is_active(self) -> bool:
        return (self.inputdetector.is_toggled and self.inputdetector.is_rmb_pressed) \
            or not self.cfg['input_settings']['right_click_toggle']

    def _stage_capture(self):
        """Newest frame, or None when the screen has not changed since the last one."""
        return self.pipeline.grab(self.camera)

    def _stage_detect(self, frame):
        """GPU half: inference + HSV. Returns (results_xywh, bypass_rows)."""
        results, bypass_crosshair_rows = self.pipeline.run(frame)
        results[:, 0:4] = xyxy2xywh(results[:, 0:4])
        # same detections to the last bit as the previous frame: the same image (the game did not
        # present a new frame, or it hitched). See _aim_with_controller
        prev = getattr(self, '_prev_results', None)
        self._same_dets = (prev is not None and len(results) > 0 and prev.shape == results.shape
                           and np.array_equal(prev, results))
        self._prev_results = results.copy()
        return results, bypass_crosshair_rows

    def _camera_shift(self):
        """Screen px the camera has turned since the start (bot + hand, minus recoil pulls), as
        visible on this frame; None without the aim controller's camera log. Accumulated frame by
        frame at each frame's zoom: never the count total times the current px per count, which
        jumps when the zoom changes (see AimController.update)."""
        ctrl = getattr(self, 'aim_controller', None)
        t = getattr(self, '_t_grab', None)
        if ctrl is None or t is None or not ctrl.features["tracker_cmc"]:
            return None
        cx, cy = ctrl._cam(t - ctrl.delay_ns)
        prev = getattr(self, '_cam_prev', None)
        sx, sy = getattr(self, '_cam_shift', (0.0, 0.0))
        # did camera movement reach the screen since the last frame (stale-frame check)
        self._cam_moved = prev is not None and abs(cx - prev[0]) + abs(cy - prev[1]) >= 1.0
        if prev is not None:
            fx, fy = ctrl.px_per_count(self.target_selector.zoom)
            sx, sy = sx + fx * (cx - prev[0]), sy + fy * (cy - prev[1])
        self._cam_prev, self._cam_shift = (cx, cy), (sx, sy)
        return sx, sy

    def _stage_track(self, results, bypass_crosshair_rows):
        # Camera-motion compensation: the tracker matches boxes by overlap, so a fast camera turn
        # (more than about a box width between frames) broke every match at once and all tracks
        # restarted with new ids, which made the target selector hop between them (recordings:
        # 41-180 such frames per session, median turn 18-50 counts against 2-5 normally). With the
        # camera's own turn added, boxes only move by what the targets did.
        shift = self._camera_shift()
        if shift is not None and len(results):
            results = results.copy()
            results[:, 0] += shift[0]
            results[:, 1] += shift[1]
        self.tracker.update(results)  # expects (N, 6) [x, y, w, h, conf, cls]
        self.tracker.multi_predict(tracks=None)  # ultralytics expects stracks, our custom impl uses internal state (tracks arg unused)
        tracked_detections = self.tracker.get_active_tracks_with_lifetime()  # returns (M, 10) [x1,y1,x2,y2,track_id,score,cls,idx,start_frame,last_frame]
        if shift is not None and len(tracked_detections):
            tracked_detections = tracked_detections.copy()
            tracked_detections[:, [0, 2]] -= shift[0]
            tracked_detections[:, [1, 3]] -= shift[1]
        if bypass_crosshair_rows.shape[0]:
            tracked_detections = np.concatenate([tracked_detections, crosshair_rows_to_tracked(bypass_crosshair_rows)], axis=0)
        return tracked_detections

    def _stage_aim(self, tracked_detections, aimbot_active):
        # every frame, firing or not, so the sticky target is the one on screen longest
        self.target_selector.refresh_target_memory(tracked_detections)
        self._frame_count += 1

        # update tracker max_time_lost with real fps every 60 frames
        if self._frame_count % 60 == 0 and len(self.fps_tracker.buffer) == self.fps_tracker.fps_buffer_len:
            real_fps = self.fps_tracker.get_fps()
            self.tracker.max_time_lost = int(real_fps / 30.0 * self.tracker.args.track_buffer)

        raw_deltas = (0, 0)
        scaled_deltas = (0, 0)
        if self.inputdetector.is_rmb_pressed:
            self.target_selector.update_zoom_interpolation()  # while right clicking we interpolate zoom till final zoom level
        else:
            self.target_selector.reset_zoom()
            self.target_selector.forget_crosshair()

        ctrl = getattr(self, 'aim_controller', None)
        if aimbot_active and len(tracked_detections) > 0:
            raw_deltas, scaled_deltas = self.aimbot(tracked_detections)
        elif ctrl is not None:
            ctrl.update(0, None, None, self.target_selector.zoom)  # not aiming: drop the target state

        if self.cfg['targeting_settings']['lead_target'] and ctrl is None:
            self.target_selector.update_movement_buffer(raw_deltas)

        self._apply_recoil_pull()

        self.fps_tracker.update()
        if self.cfg['logging']['print_fps']:
            self.fps_tracker.print_fps()
        return raw_deltas, scaled_deltas

    def _apply_recoil_pull(self) -> None:
        """Recoil pull while ADS, either once per LMB press or for as long as it is held.

        continuous_pull_down makes on_click_pull_down_px a RATE (px/sec) divided across
        frames, not a per-frame amount — 16 px/frame at 144fps would be 2300 px/s.
        Spread out by the mouse thread if it is on, otherwise it goes out as one step.

        The edge is tracked even on frames that don't pull, so clicking without ADS and
        then holding both doesn't fire a pull without a fresh click.
        """
        inp = self.cfg['input_settings']
        px = inp.get('on_click_pull_down_px', 0)
        if not px:
            return
        down = self.inputdetector.is_lmb_pressed
        armed = (down and self.inputdetector.is_toggled
                 and self.inputdetector.is_rmb_pressed)
        amount = 0.0
        if inp.get('continuous_pull_down', False):
            fps = self.fps_tracker.get_fps()
            if armed and fps > 0:   # 0 while the fps buffer warms up
                amount = float(px) / fps
        elif armed and not self._lmb_was_down:
            amount = float(px)
        if amount:
            self.mousemover.pull(0.0, amount)
            ctrl = getattr(self, 'aim_controller', None)
            if ctrl is not None:  # cancels the game's kick, so the controller must not undo it
                ctrl.note_pull(time.perf_counter_ns(), 0.0, amount)
        self._lmb_was_down = down

    def _stage_render(self, frame, tracked_detections, raw_deltas, scaled_deltas):
        if self.gui_manager:
            self.gui_manager.render(frame=frame,
                                    tracked_detections=tracked_detections,
                                    is_rmb_pressed=self.inputdetector.is_rmb_pressed,
                                    raw_deltas=raw_deltas,
                                    scaled_deltas=scaled_deltas)

    # --- loops ----------------------------------------------------------------

    def _step(self, aimbot_active: bool):
        """One frame: capture, detect, track, aim, render. Returns the frame, or None if the
        screen sent nothing new (nothing else runs then)."""
        frame = self._stage_capture()
        if frame is None:
            return None
        t_grab = self._t_grab = time.perf_counter_ns()
        results, bypass = self._stage_detect(frame)
        tracked_detections = self._stage_track(results, bypass)
        raw_deltas, scaled_deltas = self._stage_aim(tracked_detections, aimbot_active)
        if self.recorder is not None:
            self._record_frame(t_grab, frame, tracked_detections, aimbot_active, raw_deltas, scaled_deltas)
        self._stage_render(frame, tracked_detections, raw_deltas, scaled_deltas)
        return frame

    def _record_frame(self, t_grab, frame, tracked_detections, aimbot_active, raw_deltas, scaled_deltas):
        """One frames.jsonl line. t_grab: perf_counter_ns when the frame came back from capture;
        t_aim: after targeting, i.e. when this frame's movement was queued. tracks: tracker rows
        [x1, y1, x2, y2, track_id, score, cls, idx, start_frame, last_frame] in capture px.
        raw: aim deltas before sensitivity; sent: the counts queued for the mouse. target:
        [track_id, distance, screen_drop, lead_x, lead_y] of the aimed-at track, null if none
        (distance/drop/lead null when drop prediction / lead are off). img: true if this frame was
        also saved as frames/<i>.png."""
        ts = self.target_selector
        aim, ts.last_aim = ts.last_aim, None
        inp = self.inputdetector
        ctrl = None
        c = getattr(self, 'aim_controller', None)
        if c is not None and c.last:
            ctrl = dict(delay_ms=c.delay_ns / 1e6, **{k: [round(float(x), 3) for x in v] for k, v in c.last.items()})
            ctrl['stale'] = bool(getattr(self, '_same_dets', False) and getattr(self, '_cam_moved', False))
        t_aim = time.perf_counter_ns()
        flow = None
        if getattr(self, 'flow', None) is not None:
            res = self.flow.update(frame)
            if res is not None:
                turn, shifts, conf, static = res
                flow = dict(turn=[round(float(turn[0]), 3), round(float(turn[1]), 3)],
                            tiles=np.round(shifts, 2).ravel().tolist(), conf=np.round(conf, 3).tolist(),
                            static=int(static.sum()))
        self.recorder.frame(dict(
            i=self._frame_count, t_grab=t_grab, t_aim=t_aim, flow=flow,
            active=bool(aimbot_active), rmb=bool(inp.is_rmb_pressed), lmb=bool(inp.is_lmb_pressed),
            zoom=round(float(ts.zoom), 4), raw=[float(v) for v in raw_deltas],
            sent=[int(v) for v in scaled_deltas],
            tracks=np.round(tracked_detections, 2),
            target=None if aim is None else [None if v is None else round(float(v), 3) for v in aim],
            ctrl=ctrl, img=self.recorder.image(self._frame_count, t_grab, frame)))

    def main(self):
        log("Entering main loop", "INFO")
        try:
            while True:
                aimbot_active = self._is_active()
                if not aimbot_active:
                    # throttling so when scanning we dont use all resources
                    time.sleep(self.cfg['other']['inactive_throttle_ms'] / 1000)
                self._step(aimbot_active)

        except KeyboardInterrupt:
            log("\nShutting down...", "INFO")
            self.cleanup()
            sys.exit(0)  # Clean exit

        except Exception:
            log(f"Fatal error: {traceback.format_exc()}", "ERROR")
            self.cleanup()
            sys.exit(1)

    def aimbot(self, detections: np.ndarray):
        """
        Args:
            detections: (n, 10) array [x1, y1, x2, y2, track_id, score, cls, idx, start_frame, last_frame]
                        Typically from BYTETracker (BetterBYTETracker lib).get_active_tracks_with_lifetime()
        """
        min_age = self.cfg['targeting_settings']['min_frames_to_target']
        lifetimes = detections[:, 9] - detections[:, 8]  # last_frame - start_frame
        # min_age gates TRACK stability. rows that skipped the tracker (track_id -1, see
        # hsv_settings.bypass_tracker) have no lifetime to speak of â€” they are direct
        # per-frame measurements, and the reticle is one of them. gating those would drop
        # the crosshair before _get_crosshair ever sees it, silently falling back to the
        # window center.
        untracked = detections[:, 4] < 0
        filtered_detections = detections[(lifetimes >= min_age) | untracked]
        
        raw_deltas = (0,0)
        scaled_deltas = (0,0)
        ctrl = getattr(self, 'aim_controller', None)
        if ctrl is not None:
            return self._aim_with_controller(ctrl, filtered_detections)
        if len(filtered_detections) > 0:
            raw_deltas = self.target_selector.get_deltas(filtered_detections)
            if raw_deltas != (0,0):
                scaled_deltas = self.mousemover.move_mouse_humanized(raw_deltas[0],raw_deltas[1])
        return raw_deltas, scaled_deltas

    def _aim_with_controller(self, ctrl, detections):
        """aim_controller path: the target selector still picks the target and the aim point
        (head offset, drop); the controller turns that into mouse counts, lead included."""
        ts = self.target_selector
        ts.last_pick = None
        if len(detections) > 0:
            ts.get_deltas(detections)
        pick = ts.last_pick
        t_grab = getattr(self, '_t_grab', None) or time.perf_counter_ns()
        if ctrl.features["stale_hold"] and getattr(self, '_same_dets', False) and getattr(self, '_cam_moved', False):
            # Stale frame: the camera turned but the picture did not change, so this is an old
            # image. Updating on it would read the turn as the target running away (recordings:
            # errors frozen for 4+ frames while the controller estimated 5000-8000 px/s and
            # flicked). Hold: send nothing, keep the filter as it was.
            self._stale_frames = getattr(self, '_stale_frames', 0) + 1
            return (round(pick['err'][0]), round(pick['err'][1])) if pick else (0, 0), (0, 0)
        if pick is None:
            ctrl.update(t_grab, None, None, ts.zoom)
            return (0, 0), (0, 0)
        lead = self.cfg['targeting_settings']['lead_target']
        dx, dy = ctrl.update(t_grab, pick['err'], pick['tid'], ts.zoom,
                             tof_s=pick['tof'] if lead else 0.0, distance=pick['dist'], px_per_rad=pick['ppr'],
                             xhair=pick['xhair'])
        sent = self.mousemover.move_counts(dx, dy)
        return (round(pick['err'][0]), round(pick['err'][1])), sent


    def cleanup(self):
        # Python GC + process exit reclaim GPU memory and module state on their own.
        # Only two handles are worth releasing explicitly:
        #   - camera.release(): betterercam holds OS capture handles (DXGI/nvidia),
        #     releasing avoids leaving them dangling if we ever do an in-process restart.
        #   - gui_manager.cleanup(): destroys cv2 windows / DPG context cleanly.
        log("STARTING CLEANUP", "INFO")
        try:
            if getattr(self, 'inputdetector', None):
                self.inputdetector.stop()
            if getattr(self, 'user_mouse', None) is not None:
                self.user_mouse.stop()
                self.user_mouse = None
            mover = getattr(self, 'mousemover', None)
            if mover is not None and hasattr(mover, 'stop'):
                log('Stopping mouse thread', "INFO")
                mover.stop()
            if getattr(self, 'recorder', None) is not None:  # after the mouse thread, so its last sends land
                self.recorder.close()
                self.recorder = None
            if getattr(self, 'camera', None):
                log('Releasing camera', "INFO")
                self.camera.release()
                self.camera = None
            if getattr(self, 'gui_manager', None):
                log('Cleaning up GUI', "INFO")
                self.gui_manager.cleanup()
                self.gui_manager = None
        except Exception as e:
            log(f"Cleanup error: {e}", "ERROR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO11 Aimbot")
    parser.add_argument('--config', type=str, default='config/cfg.json', help='Path to the configuration file')
    parser.add_argument('--record', nargs='?', const='', default=None, metavar='DIR',
                        help='record the session for offline analysis (default dir datasets/recordings/<timestamp>)')
    parser.add_argument('--record-fps', type=float, default=15.0,
                        help='capture images saved per second while recording (PNG), 0 for none')
    parser.add_argument('--label', default=None,
                        help='label for the recording, e.g. ak_ads_wall (meta.json and the folder name)')
    parser.add_argument('--no-record-flow', action='store_true',
                        help='do not record the camera turn from the image (saves ~0.6 ms per frame)')
    args = parser.parse_args()
    log("About to create Aimbot instance and run main", "INFO")
    Aimbot(args.config, record=args.record, record_fps=args.record_fps, record_label=args.label,
           record_flow=not args.no_record_flow).main()

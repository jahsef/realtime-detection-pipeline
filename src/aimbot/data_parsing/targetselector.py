import numpy as np
import math
import logging
from collections import OrderedDict
from ..utils.utils import log
from .distance import RidgeDistance

_LOGGER = logging.getLogger('aimbot')
_DEBUG = logging.DEBUG


class RingBuffer2D:
    """Pre-allocated (capacity, 2) ring buffer. O(1) push, no per-frame allocation."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buf = np.zeros((capacity, 2), dtype=np.float64)
        self.idx = 0  # next write slot

    def push(self, x: float, y: float):
        self.buf[self.idx, 0] = x
        self.buf[self.idx, 1] = y
        self.idx = (self.idx + 1) % self.capacity

    @property
    def newest(self) -> np.ndarray:
        """Most recent entry as (2,) array."""
        return self.buf[(self.idx - 1) % self.capacity]

    def decay(self, factor: float):
        """Multiply all entries by factor (e.g. target switch momentum decay)."""
        self.buf *= factor


class _RSIChannel:
    """Single-period RSI with Wilder EMA smoothing."""

    def __init__(self, period: int):
        self.period = period
        self._prev_magnitude = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0

    def update(self, magnitude: float) -> float | None:
        """Feed magnitude, return RSI value (0-100) or None if first frame."""
        if self._prev_magnitude is None:
            self._prev_magnitude = magnitude
            return None

        change = magnitude - self._prev_magnitude
        self._prev_magnitude = magnitude
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
        self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period

        if self._avg_loss == 0:
            return None

        rs = self._avg_gain / self._avg_loss
        return 100 - 100 / (1 + rs)


class RSIDampener:
    """Multi-period RSI dampener. Combines short/medium/long RSI via RMS.
    RSI near 50 = oscillating = dampen. RSI near extremes = trending = don't dampen.
    Output factor in [0.33, 1.0]."""

    def __init__(self, periods: tuple[int, ...] = (7, 14, 28), k: float = 24):
        self._channels = [_RSIChannel(p) for p in periods]
        self.k = k

    def update(self, dx: float, dy: float) -> float:
        """Feed new delta, return combined RSI factor.

        Args:
            dx, dy: raw movement deltas this frame
        Returns:
            factor in [0.33, 1.0]
        """
        magnitude = (dx**2 + dy**2)**0.5

        factors = []
        for ch in self._channels:
            rsi = ch.update(magnitude)
            if rsi is not None:
                distance = (abs(rsi - 50) / 50) **(0.5) #can use sub 1 power scaling to punish larger oscillation more than small oscillations
                factor = 1 - math.exp(-self.k * distance)  # ~1.0 unless RSI is right at 50
                factors.append(factor)

        if not factors:
            return 1.0

        # RMS combination, capped at 1.0
        rms = (sum(f**2 for f in factors) / len(factors))**0.5
        return max(0.33, rms)
        # return 1.0  
    


class TargetSelector:
    """
    Per-frame target picking + ballistics for the aimbot.

    Public API (called from aimbot.py main loop):
      - refresh_target_memory(tracked_detections):
          Runs the LRU pick (target_lru) every frame, firing or not, so the target the
          aimbot sticks to is whatever has been on screen longest, not what it last aimed at.
      - get_deltas(filtered_detections) -> (dx, dy):
          The actual aimbot math. Re-picks the highest-priority enemy, applies head
          offset, predicts bullet drop, optionally adds momentum lead from the movement
          buffer, and returns mouse deltas to crosshair.
      - update_movement_buffer(raw_deltas):
          Feeds the raw (pre-sensitivity) aim delta into the RingBuffer used by
          lead_target for WMA velocity / RSI dampening. Call once per frame.
      - update_zoom_interpolation() / reset_zoom():
          Cubic ease-in zoom state machine. Tick the former while RMB held, call the
          latter on release. Affects FOV in distance/drop math.

    Internal state worth knowing about:
      - target_lru: OrderedDict of recently-seen track_ids; used for "stick to oldest
        target" behavior with 50% hysteresis (see _get_highest_priority_target).
      - buffer (RingBuffer2D): rolling history of mouse deltas for lead prediction.
      - zoom: current zoom level, ramps base_zoom -> final_zoom across
        zoom_interpolation_frames while ADS held.
    """

    def __init__(
            self,
            cfg: dict,
            detection_window_dim : tuple[int,int],
            screen_hw:tuple[int,int],
            fps_tracker: object
            ):
        # Tuning constants
        #for lead (momentum based leading)
        self.MOVEMENT_BUFFER_LENGTH = 512 #total ring. sized for the longest consumer
        self.WMA_WINDOW = 64 #newest N of the ring the WMA averages over. <= ring length
        self.WMA_VELOCITY_THRESHOLD = 16 #soft gating, starts thresholding @ 0.5 of this threshold. the hard gate is the num u put here
        self.BASE_LEAD_SENS = 0.45
        self.LEAD_AGE_WARMUP_FRAMES = 12 # linear warmup: 0 lead at age 0, full lead at this age
        self.TARGET_SWITCH_DECAY = 0.5 #keep 50% of old momentum when switching targets
        self.LEAD_SENS_EMA_ALPHA = 0.33 # EMA smoothing for lead_sensitivity (lower = smoother)
        self.rsi_dampener = RSIDampener(periods=(32, 128, 512), k=1) #higher k = less dampening. lower k = higher dampening, can adversely put sens low at all times rather than damping effectively
        self._lead_sens_ema = self.BASE_LEAD_SENS
        
        # Physics and targeting constants
        self.FOV_DEGREES = 80
        self.GRAVITY = 128  # Roblox default studs/s^2
        # 0.40 was tuned against the old width-only estimator, which read upright targets
        # ~7% far at ADS zoom (~10% hip fire). 0.43 keeps the same effective drop on them.
        self.DISTANCE_CALIBRATION_FACTOR = 0.43
        self.MIN_DISTANCE = 1.0  # studs; floor so degenerate boxes can't NaN the drop math
        # the crosshair detector misses the dot on ~25% of ADS frames (recordings); falling back to
        # the window centre then jumps the aim by the dot's offset, so the last position is held
        # for this many get_deltas calls first. the dot only moves with sway and recoil
        self.CROSSHAIR_HOLD_FRAMES = 12
        # while firing the detector sometimes picks something red lower in the scope (tracer, flash)
        # for a frame, ~75 px from the dot; the real dot moves < 8 px per frame (p99, recordings,
        # firing included). A detection further than this from the last position counts as a
        # miss; the allowance grows while the dot is held, since it may have drifted meanwhile
        self.CROSSHAIR_MAX_JUMP_PX = 15.0
        self.CROSSHAIR_JUMP_PER_HELD_FRAME_PX = 3.0
        self._last_crosshair = None
        self._crosshair_age = 0
        
        

        self.cfg = cfg
        # detection_window_dim is (h, w); this is consumed as an (x, y) point
        self.detection_window_center = (detection_window_dim[1]//2 , detection_window_dim[0]//2)
        self.screen_height = screen_hw[0]
        self.screen_width = screen_hw[1]
        self.base_zoom = 1.0#i have this here so in case we want to change base zoom for whatever reason
        self.zoom = self.base_zoom
        self.final_zoom = cfg['targeting_settings']['zoom']
        self.zoom_interpolation_frames = cfg['targeting_settings']['zoom_interpolation_frames']
        self.zoom_progress = 0.0
        
        self.fps_tracker = fps_tracker

        # Load targeting settings from config
        self.head_toggle = cfg['targeting_settings']['head_toggle']
        self.target_cls_id = cfg['targeting_settings']['target_cls_id']
        self.crosshair_cls_id = cfg['targeting_settings']['crosshair_cls_id']
        self.predict_drop = cfg['targeting_settings']['predict_drop']
        self.projectile_velocity = cfg['targeting_settings']['projectile_velocity']
        self.base_head_offset = cfg['targeting_settings']['base_head_offset']

        # Load sensitivity settings from config
        self.max_deltas = cfg['sensitivity_settings']['max_deltas']
        self.hfov_rad = np.deg2rad(self.FOV_DEGREES)
        self.vfov_rad = 2 * np.arctan(np.tan(self.hfov_rad/2) * (self.screen_height/self.screen_width))
        # per-track range from box shape + history; see distance.py
        self.distance = RidgeDistance(screen_hw, self.hfov_rad, detection_window_dim)
        self._tan_half_vfov = np.tan(self.vfov_rad / 2)
        self._drop_zoom = None
        self._drop_ppr = None
        self._ts = cfg['targeting_settings']

        if not 1 <= self.WMA_WINDOW <= self.MOVEMENT_BUFFER_LENGTH:
            raise ValueError(f"WMA_WINDOW {self.WMA_WINDOW} must be in "
                             f"[1, {self.MOVEMENT_BUFFER_LENGTH}]")
        self.buffer = RingBuffer2D(self.MOVEMENT_BUFFER_LENGTH)
        # linear WMA over the newest WMA_WINDOW deltas, newest weighted n, oldest 1.
        # stored oldest..newest so it dots the ring slice directly
        w = np.arange(self.WMA_WINDOW, 0, -1, dtype=np.float64)  # [n,n-1,...,1]
        self._wma_w = (w / w.sum())[::-1].copy()
        self.target_lru = OrderedDict()
        self.last_target_id = None #for target-aware momentum decay
        # (track_id, distance, screen_drop, lead_x, lead_y) of the last get_deltas pick, None if
        # it picked nothing; read by the session recorder. distance/drop/lead are None when unused
        self.last_aim = None
        # inputs for the aim controller from the last get_deltas pick, None if it picked nothing:
        # dict(err=(x, y) aim point - crosshair unrounded, tid, tof, dist, ppr). Its own lead
        # replaces lead_target's when aim_controller.enabled
        self.last_pick = None
        self._controller_on = cfg['targeting_settings'].get('aim_controller', {}).get('enabled', False)
        

    def _calculate_distance(self, detection):
        """Calibrated range in studs to a tracker row [x1, y1, x2, y2, track_id, ...].
        Call once per frame per track: it advances that track's history."""
        d = self.distance.estimate(int(detection[4]), detection, self.zoom)
        return max(self.MIN_DISTANCE, d * self.DISTANCE_CALIBRATION_FACTOR)

    def _calculate_travel_time(self, delta_x):
        time_of_flight = delta_x / self.projectile_velocity
        return time_of_flight
    
    def _calculate_bullet_drop(self, time_of_flight):
        """
        Calculate bullet drop in meters using physical projectile motion
        """
        drop = 0.5 * self.GRAVITY * (time_of_flight ** 2)
        return drop

    def _convert_to_screen_drop(self, real_drop, distance):
        if self.zoom != self._drop_zoom:
            eff_vert_fov = 2 * np.atan(self._tan_half_vfov / self.zoom)
            self._drop_ppr = self.screen_height / eff_vert_fov
            self._drop_zoom = self.zoom
        pixels_per_radian = self._drop_ppr
        angular_drop_rad = real_drop / distance
        screen_drop = angular_drop_rad * pixels_per_radian
        return screen_drop

    
        

    @staticmethod
    def _l1_distances(detections: np.ndarray, point: tuple[float, float]) -> np.ndarray:
        """(N,) L1 distance from each detection's bbox center to `point`."""
        # transposed so x1 unpacks a column, not the first row's xyxy
        x1, y1, x2, y2 = detections[:, 0:4].T
        dx = (x1 + x2) / 2 - point[0]
        dy = (y1 + y2) / 2 - point[1]
        return np.abs(dx) + np.abs(dy)

    def _get_closest_detection(self,detections:np.ndarray,reference_point:tuple[int,int]) -> tuple:
        """Closest detection to a reference point (crosshair or window center).
        Returns (detection, l1_dist)."""
        dists = self._l1_distances(detections, reference_point)
        min_idx = np.argmin(dists)
        return detections[min_idx], dists[min_idx]

    def _get_distance_to_crosshair(self,detection, crosshair):
        """L1 center distance of a single detection row from the crosshair.
        Scalar math on purpose — numpy single-row ops bench ~6x slower and this
        runs every frame inside _get_highest_priority_target."""
        x1, y1, x2, y2 = detection[:4]
        return abs((x1 + x2) / 2 - crosshair[0]) + abs((y1 + y2) / 2 - crosshair[1])

    def _get_highest_priority_target(self, detections, crosshair):

        closest, dist_closest = self._get_closest_detection(detections, crosshair)
        lru = self.target_lru
        for detection in detections:
            if detection[4] in lru:
                dist_current = self._get_distance_to_crosshair(detection, crosshair)
                
                if dist_current < dist_closest * 1.5:  # 50% hysteresis
                    self.target_lru.move_to_end(detection[4])
                    return detection
        
        # fallback to closest if weve never seen the target before
        self.target_lru[closest[4]] = True
        if len(self.target_lru) > 64:
            self.target_lru.popitem(last=False)
        return closest
    
    def _get_deltas(self,detection_xy,crosshair_xy):
        x2,y2 = detection_xy[:]
        x1,y1 = crosshair_xy[:]
        deltas = (x2-x1 , y2-y1)
        if abs(deltas[0]) < self.max_deltas and abs(deltas[1])< self.max_deltas:

            return (round(deltas[0]) , round(deltas[1]))
        else:
            return (0,0)
        
    def _get_crosshair(self,detections:np.ndarray) -> tuple[float,float]:
        # pipeline (model_predict_crosshair / hsv_predict_crosshair flags) decides
        # whether cls=crosshair rows ever reach this function. if any are present,
        # use the closest-to-window-center; otherwise fall back to window center.
        crosshair_mask = detections[:,6]  == self.crosshair_cls_id
        if crosshair_mask.any():
            X = detections[crosshair_mask]
            # true center, same as the enemy aim point; flooring biased aim up-left by up to 1 px
            cx, cy = (X[:, 0] + X[:, 2]) / 2, (X[:, 1] + X[:, 3]) / 2
            last = self._last_crosshair
            if last is None:
                i = int(np.argmin(np.abs(cx - self.detection_window_center[0]) + np.abs(cy - self.detection_window_center[1])))
                accept = True
            else:
                d = np.hypot(cx - last[0], cy - last[1])
                i = int(np.argmin(d))
                accept = d[i] <= self.CROSSHAIR_MAX_JUMP_PX + self.CROSSHAIR_JUMP_PER_HELD_FRAME_PX * self._crosshair_age
            if accept:
                self._last_crosshair = (float(cx[i]), float(cy[i]))
                self._crosshair_age = 0
                return self._last_crosshair

        if self._last_crosshair is not None and self._crosshair_age < self.CROSSHAIR_HOLD_FRAMES:
            self._crosshair_age += 1
            return self._last_crosshair
        self._last_crosshair = None
        return self.detection_window_center
    
    def _select_enemy(self, detections: np.ndarray, prioritize_oldest: bool):
        """Pick the enemy to act on from full (N, 10) tracker output.
        Returns (enemy_row, crosshair_xy), or None if no enemy-class rows exist.
        prioritize_oldest=True -> LRU + 50% hysteresis pick (mutates target_lru,
        falls back to closest internally); False -> plain closest-to-crosshair."""
        cls_mask = detections[:, 6] == self.target_cls_id
        if not cls_mask.any():
            return None
        enemies = detections[cls_mask]
        crosshair = self._get_crosshair(detections)
        if prioritize_oldest:
            pick = self._get_highest_priority_target(enemies, crosshair)
        else:
            pick, _ = self._get_closest_detection(enemies, crosshair)
        return pick, crosshair

    def update_movement_buffer(self, raw_deltas:tuple[int,int]):
        """Push this frame's raw (pre-sensitivity) aim deltas into the lead buffer.
        Raw deltas track the target's observed offset from the crosshair — feeding
        scaled (post-sens) actuation here would understate true target movement."""
        self.buffer.push(raw_deltas[0], raw_deltas[1])
    
    def forget_crosshair(self):
        """Drop the held crosshair position (out of ADS, the dot is gone)."""
        self._last_crosshair = None

    def reset_zoom(self):
        """resets zoom for when you aren't right clicking anymore"""
        self.zoom = self.base_zoom
        self.zoom_progress = 0.0
        # log(f'ZOOM RESET', "DEBUG")

    def update_zoom_interpolation(self):
        if self.zoom_progress < 1.0:
            self.zoom_progress += 1.0 / self.zoom_interpolation_frames
            self.zoom_progress = min(self.zoom_progress, 1.0)

            # Easing functions - uncomment desired curve:
            # t = self.zoom_progress  # linear
            # t = self.zoom_progress ** 2  # quadratic ease-in (slow start, fast end)
            t = self.zoom_progress ** 3  # cubic ease-in
            # t = 1 - (1 - self.zoom_progress) ** 2  # quadratic ease-out (fast start, slow end)
            # t = 1 - (1 - self.zoom_progress) ** 3  # cubic ease-out

            self.zoom = self.base_zoom + (self.final_zoom - self.base_zoom) * t
        # log(f'zoom: {self.zoom}', "DEBUG")
        
    def refresh_target_memory(self, detections: np.ndarray):
        """Run the LRU pick on the latest tracker output. Call every frame, firing or not.

        get_deltas only runs while aiming, so without this the LRU would only learn about
        targets while the aimbot is active, and "stick to the oldest target" would mean the
        one last aimed at rather than the one on screen longest. Only matters with
        prioritize_oldest, the only reader of target_lru.
        """
        if len(detections) and self._ts['prioritize_oldest']:
            self._select_enemy(detections, prioritize_oldest=True)

    def get_deltas(self,detections:np.ndarray):
        """
        processes detection array of shape (n, 10) where columns are:

        [x1, y1, x2, y2, track_id, confidence, class_id, Strack idx, start_frame, last_frame]
        """
        ts_cfg = self._ts
        self.last_aim = None
        self.last_pick = None
        selected = self._select_enemy(detections, ts_cfg['prioritize_oldest'])
        if selected is None:
            return (0,0) #no enemies
        highest_prio_enemy_detection, crosshair = selected

        x1,y1,x2,y2 = highest_prio_enemy_detection[:4]
        h = y2 - y1
        aim_x = (x1+x2)/2#getting center
        aim_y = (y1+y2)/2
        
        if self.head_toggle:
            aim_y -= h * self.base_head_offset
        
        predicted_dist = screen_drop = lead_pixels_x = lead_pixels_y = None
        predicted_bullet_travel_time = 0.0

        if self.predict_drop:
            predicted_dist = self._calculate_distance(highest_prio_enemy_detection)
            predicted_bullet_travel_time = self._calculate_travel_time(predicted_dist)
            real_drop = self._calculate_bullet_drop(predicted_bullet_travel_time)
            screen_drop = self._convert_to_screen_drop(real_drop,predicted_dist)
            aim_y -= screen_drop
            #if leading target is on then predicting drop is almost definitely on
            if ts_cfg['lead_target'] and not self._controller_on:
                #lead target function handles all the sensitivity lead scaling etc
                unscaled_deltas = self._get_deltas((aim_x, aim_y), crosshair_xy=crosshair)
                target_id = highest_prio_enemy_detection[4]
                track_age = int(highest_prio_enemy_detection[9] - highest_prio_enemy_detection[8]) # last_frame - start_frame
                lead_pixels_x, lead_pixels_y = self.lead_target(predicted_bullet_travel_time=predicted_bullet_travel_time, unscaled_deltas=unscaled_deltas, target_id=target_id, track_age=track_age)

                aim_x += lead_pixels_x#sort of acts like a momentum factor while also leading shots
                aim_y += lead_pixels_y

            if _LOGGER.isEnabledFor(_DEBUG):
                log(f'screen_drop: {screen_drop}', "DEBUG")
                log(f'\npredicted dist: {predicted_dist}', "DEBUG")
                log(f'predicted bullet travel time: {predicted_bullet_travel_time}', "DEBUG")
                log(f'predicted screen drop:{screen_drop}', "DEBUG")
        aim_xy = (aim_x, aim_y) #since tuples immutable
        deltas = self._get_deltas(aim_xy,crosshair)
        self.last_aim = (highest_prio_enemy_detection[4], predicted_dist, screen_drop, lead_pixels_x, lead_pixels_y)
        self.last_pick = dict(err=(aim_x - crosshair[0], aim_y - crosshair[1]),
                              xhair=(crosshair[0] - self.detection_window_center[0],
                                     crosshair[1] - self.detection_window_center[1]),
                              tid=highest_prio_enemy_detection[4],
                              tof=predicted_bullet_travel_time, dist=predicted_dist, ppr=self._drop_ppr)


        if _LOGGER.isEnabledFor(_DEBUG):
            log(f'aim_xy: {aim_xy}', "DEBUG")
            log(f'deltas: {deltas}', "DEBUG")

        return deltas
    
    def lead_target(self, predicted_bullet_travel_time:float, unscaled_deltas:tuple[float,float], target_id:int, track_age:int = 0):
        """
        Calculates lead offset based on tracked mouse velocity

        unscaled_deltas: raw (pre-sensitivity) deltas from crosshair to the aim point,
        fed to the RSI dampener. Returns (lead_x, lead_y) in pixels.
        """
        # Target switch detection - decay old momentum when switching targets
        if target_id != self.last_target_id:
            self.buffer.decay(self.TARGET_SWITCH_DECAY)
            if _LOGGER.isEnabledFor(_DEBUG):
                log(f'target switch detected: {self.last_target_id} -> {target_id}, decayed buffer', "DEBUG")
            self.last_target_id = target_id

        rb = self.buffer
        n = self.WMA_WINDOW
        i = rb.idx
        if i >= n:
            recent = rb.buf[i - n:i]
        else:
            recent = np.concatenate((rb.buf[i - n:], rb.buf[:i]))
        v = self._wma_w @ recent
        wma_velocity_x = v[0]
        wma_velocity_y = v[1]
        wma_velocity = (wma_velocity_x**2 + wma_velocity_y**2)**(0.5)
        # soft gate: linear ramp from 1.0 at half threshold to 0.0 at full threshold, floor 0.25
        wma_factor = max(0.25, min(1.0, 2.0 * (1.0 - wma_velocity / self.WMA_VELOCITY_THRESHOLD)))

        fps = self.fps_tracker.get_fps()
        lead_pixels_x = wma_velocity_x * fps * predicted_bullet_travel_time #pixels/frame * frames/s * s => pixels
        lead_pixels_y = wma_velocity_y * fps * predicted_bullet_travel_time

        rsi_factor = self.rsi_dampener.update(unscaled_deltas[0], unscaled_deltas[1])

        # linear warmup: no lead at age 0, full lead at LEAD_AGE_WARMUP_FRAMES
        age_factor = min(1.0, track_age / self.LEAD_AGE_WARMUP_FRAMES)

        # combine all multipliers
        raw_lead_sens = self.BASE_LEAD_SENS * wma_factor * rsi_factor * age_factor

        # EMA smoothing to stabilize lead_sensitivity across frames
        self._lead_sens_ema += self.LEAD_SENS_EMA_ALPHA * (raw_lead_sens - self._lead_sens_ema)
        lead_sensitivity = self._lead_sens_ema

        return (lead_pixels_x * lead_sensitivity, lead_pixels_y * lead_sensitivity)

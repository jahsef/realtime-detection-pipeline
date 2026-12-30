# Aim controller

`src/aimbot/data_parsing/aim_controller.py`, on with `targeting_settings.aim_controller.enabled`.
Replaces the `lead_target` momentum buffer; the target selector still picks the target and the aim
point (head offset, drop). How it works is in the module docstring.

Config holds only `enabled` and the measured `px_per_count_hip` / `px_per_count_ads`; the tuning is
`DEFAULTS` in the module. `sensitivity_settings` keep their old meaning: `overall_sens` is counts per
px of error, i.e. `overall_sens * px_per_count` of the error closed per frame (normalised to 240 fps),
and `sens_scaling` softens big errors with the old curve. Target velocity is fed forward regardless,
so a low sensitivity snaps more slowly but does not trail a moving target.

The filter works in mouse counts, not screen px: the zoom-in after RMB changes px per count every
frame, and in px that read as huge target velocity (hard flicks on acquisition).

With the controller on, the tracker also gets camera-motion compensation (`Aimbot._stage_track`):
detections are shifted by the camera's turn before matching and shifted back after, so a fast turn no
longer restarts every track with a new id (which made the target selector hop between them).

## Measured from recordings (2 sessions, windowed 1920x1080, 2026-12-28)

`scripts/fit_recording.py`:

| | value |
|---|---|
| screen delay (counts sent -> on screen) | 6-7 ms |
| px per count, ADS (zoom 1.4) | x 0.29, y 0.31 |
| px per count, hip | x 0.16, y 0.20 (few samples) |
| box jitter, camera still, ADS | ~0.35 px frame to frame (MAD), roughly independent of box size |
| mouse thread | tick 1.1 ms; half a frame's movement out by 2.0 ms, 90% by 4.2 ms |
| grab -> aim | 2.3 ms |

The old path assumed 1 count = 1 px. With `overall_sens` 0.25 it closed ~5% of the error per frame
while ADS (~85 ms to close most of a gap), which is why it trailed moving targets and lost to a hand
pulling against it.

## Simulated (`scripts/sim_aim.py`, 68 target paths, 35.5 s)

Target paths rebuilt from the recordings; closed loop through the real `DeltaDrain`, the measured
delay and the recorded box noise, with the recorded hand movement replayed. Tracking starts on target;
acquisition starts from the recorded offset.

| | tracking rms px | median | on head | acquisition median | never acquired |
|---|---|---|---|---|---|
| old bot | 24.85 | 7.42 | 30.0% | 235 ms | 69% |
| new | 1.11 | 0.77 | 97.8% | 25 ms | 0% |
| new, physical mouse not readable (Windows) | 1.50 | 0.92 | 94.6% | 26 ms | 0% |
| new, px per count 20% low / high | 1.25 / 1.12 | | 96.9 / 97.5% | 48 / 34 ms | 0% |
| new, tau 10 ms (softer) | 1.24 | 0.81 | 96.3% | 48 ms | 0% |

Settings from a coordinate search over the same paths (`--tune`). Notes:

- Full gain (`tau_s` 0) is only stable because movement in flight is subtracted. The loop tolerates
  about +-4 ms of error in the delay either way, so `auto_delay` measures it live (recovered 3, 6, 10,
  14 and 20 ms exactly in the sim).
- Without the physical mouse's speed the controller trails a steadily moving hand by speed x response
  time; `hand_window_ms` covers that.
- The integral term only integrates within `i_zone_px`; without that it winds up during acquisition.
- ~49 us per frame with `auto_delay`, ~6 us without.

Since the hand offset (the user's mouse movement is kept as an aim offset that fades over
`hand_offset_tau_s`, instead of being corrected), the sim rows that replay the recorded hand movement
are no longer a tracking score: that movement was the user fighting the old bot, and the controller
now deliberately keeps it. Use the "no hand movement" rows.

Stale frames: when the detections are bit-identical to the previous frame although camera movement
reached the screen, the image is old (the game did not present a new frame, or hitched); the bot
then holds instead of updating, which otherwise read the turn as target motion and flicked.

## Feature switches

`aim_controller.features` turns parts on and off; all false is the old controller (raw visible
error x the sensitivity curve, per 240 fps frame). Measured in the unit-test loop at overall_sens
0.25, a target moving 300 px/s:

| features | lag after 1.5 s (flat curve) | (sens_scaling 0.1) |
|---|---|---|
| none (old) | 16.6 px | 85.1 px |
| feedforward 0.5 | 8.9 px | 12.3 px |
| feedforward 1.0 | 1.2 px | 1.2 px |

`lookahead` on its own moves this by ~2 px: the lag is the proportional controller's, not the
screen delay's. `feedforward` takes a 0..1 strength. `in_flight` matters at high sensitivity
(without it the old overshoot comes back); at low sensitivity it barely changes anything.
`stale_hold` and `tracker_cmc` are read by Aimbot, the rest by the controller.

The lookahead and the bullet lead use the target velocity capped at `max_ahead_px_s` (1200 px/s,
screen px at the current zoom; code constant). Close targets gave velocity spikes (p99 2k-11k px/s
in the recordings) that threw the aim far ahead; the lead's own 24 studs/s cap is divided by
distance, so it barely limits anything close up. Feedforward keeps the uncapped velocity.

## Cost

`Aimbot._stage_aim` per frame (target pick, head offset, drop, lead, aim), strafing target plus a
second enemy, mouse stubbed, camera log fed by every send, RTX 2060 SUPER box:

| | mean | p99 |
|---|---|---|
| no controller | 58.8 us | 70 us |
| controller, deque camera log + per-candidate Python loop | 114.9 us | 133 us |
| controller, numpy camera log + vectorised delay tracker | 87.2 us | 105 us |
| controller, auto_delay off | 66.3 us | 79 us |

Most of what is left is the live delay estimate (19 candidate delays per frame): numpy per-call
overhead on arrays of 19, not the work itself.

## Recalibrating

Record a session (`./aimbot.sh --record`), ideally fullscreen and without firing, then:

    python scripts/fit_recording.py datasets/recordings/<session>
    python scripts/sim_aim.py datasets/recordings/<session> --tune

and put the printed px per count (and tuned values) in `targeting_settings.aim_controller`. The
current px per count were measured windowed; fullscreen will read larger in proportion to the view
height.

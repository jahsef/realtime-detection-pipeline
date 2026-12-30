# Recoil from camera flow: findings and a shelved idea

Tools: `scripts/demo_recoil.py` (live demo, moves the mouse), `scripts/demo_camera_flow.py --record`,
the bot's `--record` (flow per frame, `utils/camera_flow.py`). Recordings 2026-12-28 19:37-19:50
(`datasets/flow_recordings/*`, `datasets/recordings/*_aug_*`; labels say gun / wall / movement /
bots / aim).

## What works: firing rhythm

Autocorrelation of the residual turn (flow minus what mouse counts explain) gives a steady fire
rate per gun: AK ~600 RPM, AEK ~900, M60 ~550, PKM ~690, AUG ~680. The demo's detector engaged
after the 3rd shot (0.17-0.28 s) in 27 of 29 real bursts, also while moving and in bot sessions.

## What does not: the climb (how much to pull)

- The gun model and scope cover most of the 640 centre crop and kick every shot; they outvote the
  background. AK wall spray: the frames show the scene moving down (camera climbing) while flow
  read the camera moving down.
- Top rows only / side columns only: agreement with the hand (expected slope 1) still 0.3-1.0 and
  varies by session; the area above the gun is mostly sky, too little texture.
- Phase correlation range is half a tile: 20 px per frame at 20 px tiles, half resolution. Faster
  turns wrap and read garbage.
- The real climb is small for some guns (AUG: wires and rooflines barely move over 1.7 s).
- Each session starts with ~0.6 s of hand movement with a frozen picture (clicking into the game);
  drop it in analysis.

## Shelved idea: flow as trigger, pull from the crosshair error

Use the rhythm detector only to say "a spray started, at this RPM". The amount comes from what the
bot already measures every frame, target minus crosshair, which includes everything the gun does:
while firing, learn how much the controller keeps having to pull down (its integral / mean error
over whole fire periods) and apply that ahead of time for the rest of the spray. Uses only parts
that are shown to work.

Alternative if flow should measure the camera itself: flow on a downscaled full-screen capture,
regions away from gun and scope, larger tiles for range. Needs a second capture next to the bot's
640 one and new recordings.

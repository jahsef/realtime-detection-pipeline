# red_dot crosshair HSV thresholds

The `_HSV_*` constants in `src/aimbot/engine/hsv_crosshair.py` decide which pixels count as the red_dot crosshair. They use OpenCV's HSV scale, hue 0..179. A pixel passes if its circular hue distance to `COLOR_CENTER` is at most `COLOR_RANGE / 2` and its S and V are inside their ranges.

## Current values (second fit)

| | Hue | S | V |
|---|---|---|---|
| center / range | 0 / 2 (179, 0, 1) | 150..214 | 160..234 |

Fitted on 2026-12-27 with:

```
python scripts/optimize_hsv.py --pos crosshair_hsv.txt \
    --neg tracer_hsv.txt non_tracer_hsv.txt non_crosshair_hsv.txt \
    --prefix _HSV --beta 0.5 --margin 0.1
```

- **Positives:** `data/crosshair_hsv.txt`, 306 crosshair pixels from two sampling sessions with `scripts/pixel_hsv.py`.
  - First session: 145 samples.
  - Second session: 161 samples. It had 162; one green misclick, (96, 75, 125), was removed because it stretched the hue limit across half the hue circle.
- **Negatives:** 1214 in total.
  - `data/tracer_hsv.txt`: 33 samples.
  - `data/non_tracer_hsv.txt`: 80 samples; one out-of-range row is dropped.
  - `data/non_crosshair_hsv.txt`: 1101 samples (628 + 473 from the two sessions).
- **`--beta 0.5`:** maximise F-beta with β = 0.5. A false positive costs more than a missed crosshair pixel (precision over recall).
- **`--margin 0.1`:** the box may reach at most 10% past the positives' observed range.

The `data/*.txt` files are gitignored. The tracer and non-tracer files are on `origin/main`.

The hue window is narrow because 94% of the second session's crosshair samples are exactly hue 179 or 0. It drops the pinkish 161..176 hues that some first-session samples had. Checked live with `scripts/oneoff_hsv_compare_viewer.py` before adopting.

## Previous values

| | Hue | S | V | Notes |
|---|---|---|---|---|
| first fit | 172 / 20 (162..179, 0..2) | 150..225 | 160..224 | first session only (145 / 741 samples), same command; qualitatively fewer FPs than hand-tuned |
| hand-tuned | 0 / 10 (175..179, 0..5) | 161..255 (160 before the tracer cut) | 140..255 | tuned by eye with `scripts/view_crosshair.py` |

## Scores on all current samples (306 crosshair / 1214 negatives)

| | Precision | Recall | Crosshair caught | False positives |
|---|---|---|---|---|
| hand-tuned | 0.673 | 0.745 | 228 | 111 |
| first fit | 0.794 | 0.745 | 228 | 59 |
| current (second fit) | 0.943 | 0.758 | 232 | 14 |
| β = 1, same data (for reference) | 0.933 | 0.771 | 236 | 17 |

The β = 1 fit is hue 1 / 4, S 147..214, V 160..234.

The current fit is scored on the samples it was fitted on, so expect it to do somewhat worse on new footage.

## Notes

- **Hue rounding:** the kernel truncates hue where OpenCV (`pixel_hsv.py`) rounds, so a sampled hue can read 1 lower in the kernel. Example: rgb(184, 75, 65) is hue 3 in OpenCV and 2 in the kernel.
- **Nametag reds:** rgb(184, 75, 65) and rgb(208, 84, 73) have kernel hue 2. That is outside the window, so the color gate now rejects them. The voting stage still handles other red false positives, and the tests paint their false-positive bars in the reticle's own red for that reason.
- **Old reference reticle colour:** rgb(222, 40, 14), HSV (4, 239, 222), from an older note, is outside the box. The test fixtures use rgb(204, 58, 58), HSV (0, 183, 204), which is typical of the sampled crosshair.
- **Refitting:** sample more pixels into the `data/` files, rerun the command above, then preview with `python scripts/view_crosshair.py` or the comparison viewer.

# red_dot crosshair HSV thresholds

The `_HSV_*` constants in `src/aimbot/engine/hsv_crosshair.py` gate which pixels count as the
red_dot crosshair (OpenCV HSV scale, hue 0..179; a pixel passes if its circular hue distance to
`COLOR_CENTER` is at most `COLOR_RANGE / 2` and S, V are inside their ranges).

## Current values (fitted)

| | Hue | S | V |
|---|---|---|---|
| center / range | 172 / 20 (162..179, 0..2) | 150..225 | 160..224 |

Fitted on 2026-12-27 with:

```
python scripts/optimize_hsv.py --pos crosshair_hsv.txt \
    --neg tracer_hsv.txt non_tracer_hsv.txt non_crosshair_hsv.txt \
    --prefix _HSV --beta 0.5 --margin 0.1
```

- **Positives:** `data/crosshair_hsv.txt`, 145 crosshair pixels sampled with `scripts/pixel_hsv.py`.
- **Negatives:** 741 in total.
  - `data/tracer_hsv.txt`: 33 tracer pixels.
  - `data/non_tracer_hsv.txt`: 80 pixels; one out-of-range row is dropped.
  - `data/non_crosshair_hsv.txt`: 628 pixels.
- **`--beta 0.5`:** maximise F-beta with β = 0.5, so a false positive costs more than a missed crosshair pixel (precision over recall).
- **`--margin 0.1`:** the box may reach at most 10% past the positives' observed range.

The `data/*.txt` files are gitignored. The tracer and non-tracer files are on `origin/main`.

## Previous values (hand-tuned)

Tuned by eye with `scripts/view_crosshair.py`:

| | Hue | S | V |
|---|---|---|---|
| center / range | 0 / 10 (175..179, 0..5) | 161..255 (160 before the tracer cut) | 140..255 |

## Scores on the samples above

| | Precision | Recall | Crosshair caught | False positives |
|---|---|---|---|---|
| previous (hand-tuned) | 0.720 | 0.586 | 85/145 | 33/741 |
| current (fitted) | 0.860 | 0.676 | 98/145 | 16/741 |

These scores are measured on the same samples the box was fitted on, so expect the fitted box to do somewhat worse on new footage.

Checked live against the previous values with `scripts/oneoff_hsv_compare_viewer.py`: qualitatively fewer false positives.

Other fits on the same data, for reference:

| Settings | Precision | Recall | Notes |
|---|---|---|---|
| β = 1, margin 0.2 | 0.696 | 0.917 | 179 / 12, S 85..246, V 160..224 |
| β = 0.6 or 0.75, margin 0.2 | 0.860 | 0.676 | same samples kept as the current box, wider edges |
| β = 0.4, margin 0.1 | 0.860 | 0.676 | same as current |
| β = 0.3, margin 0.1 | 0.859 | 0.421 | recall halves, no precision gain |
| β = 0.2, margin 0.1 | 1.000 | 0.131 | 19/145 caught, unusable |

About 86% precision is the ceiling for a usable box on these samples. The remaining false positives are reds the same colour as the crosshair, so the voting / suppression stage has to handle them.

## Notes

- **Hue rounding:** the kernel truncates hue where OpenCV (`pixel_hsv.py`) rounds, so a sampled hue can read 1 lower in the kernel. Example: rgb(184, 75, 65) is hue 3 in OpenCV and hue 2 in the kernel.
- **The old reference reticle colour no longer passes:** rgb(222, 40, 14), HSV (4, 239, 222), from an older note, is outside the fitted box. The test fixtures now use rgb(204, 58, 58), HSV (0, 183, 204), which is typical of the sampled crosshair.
- **Refitting:** sample more pixels into the `data/` files, rerun the command above, then preview with `python scripts/view_crosshair.py`.

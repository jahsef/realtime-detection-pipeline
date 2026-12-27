"""Fit an HSV box (the crosshair kernels' format) separating positive from negative samples.

Each sample file holds one "h,s,v" per line (OpenCV scale), e.g. from scripts/pixel_hsv.py.
Coordinate search over the six box edges (hue low/high, S min/max, V min/max):
sweep one parameter over current +/- radius with the others held, keep the best F-beta (wider box on
ties), and halve the radius whenever a full pass finds nothing better. The box stays within the
positives' observed range widened by --margin (default MARGIN). --beta < 1 weights precision over recall (false
positives cost more than misses). Prints constants for src/aimbot/engine/hsv_crosshair.py.

    python scripts/optimize_hsv.py                              # tracer: tracer vs non_tracer
    python scripts/optimize_hsv.py --pos crosshair_hsv.txt \\
        --neg tracer_hsv.txt non_tracer_hsv.txt --prefix _HSV   # red_dot crosshair
"""
import argparse
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
MARGIN = 0.2


def load(name):
    rows = [[int(t) for t in line.split(",")] for line in (DATA / name).read_text().splitlines() if line.strip()]
    hsv = np.array(rows)
    bad = (hsv[:, 1:] > 255).any(axis=1)
    if bad.any():
        print(f"{name}: dropping out-of-range rows {hsv[bad].tolist()}")
    hsv = hsv[~bad]
    hsv[:, 0] %= 180
    return hsv


def circ_dist(h, c):
    d = np.abs(h - c) % 180
    return np.minimum(d, 180 - d)


def observed_hue_arc(h):
    hs = np.sort(np.unique(h))
    gaps = np.diff(np.append(hs, hs[0] + 180))
    i = np.argmax(gaps)
    lo = hs[(i + 1) % len(hs)]
    length = (hs[i] - lo) % 180
    return lo, length


def fit(pos, neg, max_half, obs_center, s_lim, v_lim, beta=1.0):
    """Best F-beta box as (c, half, smin, smax, vmin, vmax), and its F-beta."""
    pts = np.vstack([pos, neg])
    is_pos = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    H, S, V = pts.T
    n_pos = len(pos)

    # hue is searched as two edges (offsets from base) so either edge moves alone; the kernel's
    # window is centre +/- half, so an odd-width span loses its top hue
    base = int(np.floor(obs_center))

    def hue_window(lo_off, hi_off):
        half = (hi_off - lo_off) // 2
        return (base + lo_off + half) % 180, half

    def score(boxes):
        """F1 and width of each box in an (n, 6) array; -1 for boxes outside the limits."""
        a, b, smin, smax, vmin, vmax = (boxes[:, i:i + 1] for i in range(6))
        c, half = hue_window(a, b)
        inside = ((circ_dist(H, c) <= half) & (S >= smin) & (S <= smax) & (V >= vmin) & (V <= vmax))
        tp, fp = (inside & is_pos).sum(1), (inside & ~is_pos).sum(1)
        b2 = beta * beta
        f1 = (1 + b2) * tp / (tp + b2 * n_pos + fp)                            # F-beta; fn = n_pos - tp
        valid = ((half[:, 0] >= 0) & (circ_dist(c[:, 0], obs_center) + half[:, 0] <= max_half)
                 & (smin[:, 0] <= smax[:, 0]) & (vmin[:, 0] <= vmax[:, 0]))
        width = ((2 * half[:, 0] + 1) / (2 * max_half + 1) + (smax - smin)[:, 0] / (s_lim[1] - s_lim[0])
                 + (vmax - vmin)[:, 0] / (v_lim[1] - v_lim[0]))
        return np.where(valid, f1, -1.0), width

    lo = np.array([-max_half - 1, -max_half - 1, s_lim[0], s_lim[0], v_lim[0], v_lim[0]])
    hi = np.array([max_half + 1, max_half + 1, s_lim[1], s_lim[1], v_lim[1], v_lim[1]])
    box = np.array([-max_half + 1, max_half - 1, *s_lim, *v_lim])             # start from the widest box
    (f1,), (width,) = score(box[None])
    radius = (hi - lo).astype(float)                                         # start by sweeping everything
    while True:
        improved = False
        for i in range(6):
            r = int(radius[i])
            vals = np.arange(box[i] - r, box[i] + r + 1)
            vals = vals[(vals >= lo[i]) & (vals <= hi[i])]
            cands = np.repeat(box[None], len(vals), 0)
            cands[:, i] = vals
            f, w = score(cands)
            j = np.lexsort((-w, -np.round(f, 9)))[0]                           # best F1, then widest
            if f[j] > f1 + 1e-9 or (abs(f[j] - f1) <= 1e-9 and w[j] > width + 1e-9):
                box, f1, width, improved = cands[j], f[j], w[j], True
        if not improved:
            if radius.max() <= 1:
                break
            radius = np.maximum(radius / 2, 1)
    c, half = hue_window(box[0], box[1])
    return (int(c), int(half), *(int(x) for x in box[2:])), float(f1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pos", default="tracer_hsv.txt", help="positive samples, in data/")
    ap.add_argument("--neg", nargs="+", default=["non_tracer_hsv.txt"], help="negative samples, in data/")
    ap.add_argument("--prefix", default="_TRACER_HSV", help="constant name prefix to print")
    ap.add_argument("--beta", type=float, default=1.0, help="F-beta; < 1 favours precision")
    ap.add_argument("--margin", type=float, default=MARGIN, help="how far past the positives' range the box may reach")
    args = ap.parse_args()
    pos = load(args.pos)
    neg = np.vstack([load(n) for n in args.neg])
    print(f"{len(pos)} positives ({args.pos}), {len(neg)} negatives ({', '.join(args.neg)})")

    arc_lo, arc_len = observed_hue_arc(pos[:, 0])
    obs_center = (arc_lo + arc_len / 2) % 180
    max_half = int(arc_len / 2 * (1 + args.margin))
    s_lim = (int(np.ceil(pos[:, 1].min() * (1 - args.margin))), min(255, int(pos[:, 1].max() * (1 + args.margin))))
    v_lim = (int(np.ceil(pos[:, 2].min() * (1 - args.margin))), min(255, int(pos[:, 2].max() * (1 + args.margin))))
    print(f"limits: hue arc {arc_lo}..{(arc_lo + arc_len) % 180} (center {obs_center:.1f}, half-range <= {max_half}), "
          f"S [{s_lim[0]},{s_lim[1]}], V [{v_lim[0]},{v_lim[1]}]")

    (c, half, smin, smax, vmin, vmax), f1 = fit(pos, neg, max_half, obs_center, s_lim, v_lim, args.beta)

    def inside(x):
        return ((circ_dist(x[:, 0], c) <= half) & (x[:, 1] >= smin) & (x[:, 1] <= smax)
                & (x[:, 2] >= vmin) & (x[:, 2] <= vmax))
    hit, fp = inside(pos), inside(neg)
    tp = hit.sum()
    print(f"F{args.beta:g} {f1:.3f}  precision {tp / max(1, tp + fp.sum()):.3f}  recall {tp / len(pos):.3f}  "
          f"TP {tp}/{len(pos)}  FP {fp.sum()}/{len(neg)}")
    for p in pos[~hit]:
        print(f"  missed positive {p.tolist()}")
    for p in neg[fp]:
        print(f"  false positive {p.tolist()}")
    k = args.prefix
    print(f"\n{k}_COLOR_CENTER = {c}\n{k}_COLOR_RANGE = {2 * half}\n{k}_S_MIN = {smin}\n{k}_S_MAX = {smax}\n"
          f"{k}_V_MIN = {vmin}\n{k}_V_MAX = {vmax}")


if __name__ == "__main__":
    main()

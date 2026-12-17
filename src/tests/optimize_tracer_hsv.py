from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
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


def main():
    pos = load("tracer_hsv.txt")
    neg = load("non_tracer_hsv.txt")
    pts = np.vstack([pos, neg])
    is_pos = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.float32)
    is_neg = 1 - is_pos
    H, S, V = pts[:, 0], pts[:, 1], pts[:, 2]

    arc_lo, arc_len = observed_hue_arc(pos[:, 0])
    obs_center = (arc_lo + arc_len / 2) % 180
    obs_half = arc_len / 2
    max_half = int(obs_half * (1 + MARGIN))
    s_lo, s_hi = int(np.ceil(pos[:, 1].min() * (1 - MARGIN))), min(255, int(pos[:, 1].max() * (1 + MARGIN)))
    v_lo, v_hi = int(np.ceil(pos[:, 2].min() * (1 - MARGIN))), min(255, int(pos[:, 2].max() * (1 + MARGIN)))
    print(f"limits: hue arc {arc_lo}..{(arc_lo + arc_len) % 180} (center {obs_center:.1f}, half-range <= {max_half}), "
          f"S [{s_lo},{s_hi}], V [{v_lo},{v_hi}]")

    # an optimal bound sits at its limit or one step short of a negative; anything else could widen for free
    def lower_cands(vals, lo, hi):
        return np.unique(np.clip(np.r_[lo, vals + 1], lo, hi))

    def upper_cands(vals, lo, hi):
        return np.unique(np.clip(np.r_[hi, vals - 1], lo, hi))

    smin_c, smax_c = lower_cands(neg[:, 1], s_lo, s_hi), upper_cands(neg[:, 1], s_lo, s_hi)
    vmin_c, vmax_c = lower_cands(neg[:, 2], v_lo, v_hi), upper_cands(neg[:, 2], v_lo, v_hi)
    s_pairs = np.array([(a, b) for a in smin_c for b in smax_c if a <= b])
    v_pairs = np.array([(a, b) for a in vmin_c for b in vmax_c if a <= b])

    S_mask = ((S >= s_pairs[:, :1]) & (S <= s_pairs[:, 1:])).astype(np.float32)
    V_mask = ((V >= v_pairs[:, :1]) & (V <= v_pairs[:, 1:])).astype(np.float32)
    s_width = (s_pairs[:, 1] - s_pairs[:, 0] + 1) / (s_hi - s_lo + 1)
    v_width = (v_pairs[:, 1] - v_pairs[:, 0] + 1) / (v_hi - v_lo + 1)
    sv_vol = np.outer(s_width, v_width)

    best = (-1.0, -1.0, None)
    n_pos = len(pos)
    for c in range(180):
        slack = max_half - circ_dist(c, obs_center)
        for half in range(0, int(np.floor(slack + 1e-9)) + 1):
            h_in = (circ_dist(H, c) <= half).astype(np.float32)
            tp = (S_mask * (h_in * is_pos)) @ V_mask.T
            fp = (S_mask * (h_in * is_neg)) @ V_mask.T
            f1 = 2 * tp / (tp + fp + n_pos)
            vol = sv_vol * (2 * half + 1) / (2 * max_half + 1)
            score = f1 + vol * 1e-6
            i = np.unravel_index(np.argmax(score), score.shape)
            if f1[i] > best[0] + 1e-9 or (abs(f1[i] - best[0]) <= 1e-9 and vol[i] > best[1]):
                best = (f1[i], vol[i], (c, half, *s_pairs[i[0]], *v_pairs[i[1]]))

    f1, vol, (c, half, smin, smax, vmin, vmax) = best
    pred = (circ_dist(H, c) <= half) & (S >= smin) & (S <= smax) & (V >= vmin) & (V <= vmax)
    tp, fp = int((pred & (is_pos == 1)).sum()), int((pred & (is_neg == 1)).sum())
    print(f"F1 {f1:.3f}  TP {tp}/{n_pos}  FP {fp}/{len(neg)}  volume {vol:.1%} of allowed box")
    for p in pts[(is_pos == 1) & ~pred]:
        print(f"  missed tracer {p.tolist()}")
    for p in pts[(is_neg == 1) & pred]:
        print(f"  false positive {p.tolist()}")
    print(f"\n_HSV_COLOR_CENTER = {c}\n_HSV_COLOR_RANGE = {2 * half}\n_HSV_S_MIN = {smin}\n_HSV_S_MAX = {smax}\n"
          f"_HSV_V_MIN = {vmin}\n_HSV_V_MAX = {vmax}")


if __name__ == "__main__":
    main()

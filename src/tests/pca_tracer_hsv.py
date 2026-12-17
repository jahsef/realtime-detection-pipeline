from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"


def load(name):
    rows = []
    for line in (DATA / name).read_text().splitlines():
        if line.strip():
            rows.append([float(t) for t in line.split(",")])
    hsv = np.array(rows)
    bad = (hsv[:, 1:] > 255).any(axis=1)
    if bad.any():
        print(f"{name}: dropping out-of-range rows {hsv[bad].astype(int).tolist()}")
    return hsv[~bad]


# hue is circular (0 and 179 are both red), so embed in the HSV cone instead of using raw H
def cone(hsv):
    theta = np.deg2rad(hsv[:, 0] * 2)
    s, v = hsv[:, 1], hsv[:, 2]
    return np.column_stack([s * np.cos(theta), s * np.sin(theta), v])


def main():
    pos = load("tracer_hsv.txt")
    neg = load("non_tracer_hsv.txt")
    X = cone(np.vstack([pos, neg]))
    mean = X.mean(axis=0)
    _, sv, Vt = np.linalg.svd(X - mean, full_matrices=False)
    explained = sv**2 / (sv**2).sum()
    Z = (X - mean) @ Vt[:2].T
    zp, zn = Z[: len(pos)], Z[len(pos):]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    ax1.scatter(zp[:, 0], zp[:, 1], c="red", label=f"tracer ({len(pos)})")
    ax1.scatter(zn[:, 0], zn[:, 1], c="gray", label=f"non-tracer ({len(neg)})")
    ax1.set_xlabel(f"PC1 ({explained[0]:.0%})")
    ax1.set_ylabel(f"PC2 ({explained[1]:.0%})")
    ax1.set_title("PCA of HSV cone (S·cosH, S·sinH, V)")
    ax1.legend()

    ax2.remove()
    ax2 = fig.add_subplot(1, 2, 2, projection="polar")
    ax2.scatter(np.deg2rad(pos[:, 0] * 2), pos[:, 1], c=pos[:, 2], cmap="Reds", vmin=0, vmax=255, edgecolors="k", label="tracer")
    ax2.scatter(np.deg2rad(neg[:, 0] * 2), neg[:, 1], c=neg[:, 2], cmap="Greys", vmin=0, vmax=255, marker="x", label="non-tracer")
    ax2.set_title("hue angle vs saturation radius (shade = V)")
    ax2.legend(loc="lower right")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

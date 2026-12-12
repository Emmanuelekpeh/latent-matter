"""Render the dumped follow snapshots: row 1 = target (MotionBricks frame), row 2 = matter, row 3 = difference (green = both, red = missing matter, blue = extra matter). Front view (x right, y up)."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

base = sys.argv[1]
N = 28
frames = json.load(open(base + ".meta.json"))
raw = np.fromfile(base + ".bin", np.uint8).reshape(len(frames), 2, N, N, N)  # [snap, matter/target, z, y, x]
fig, ax = plt.subplots(3, len(frames), figsize=(1.5 * len(frames), 5.0))
for k, f in enumerate(frames):
    mat, tgt = raw[k, 0].any(axis=0)[::-1], raw[k, 1].any(axis=0)[::-1]  # collapse z -> [y,x]
    ax[0, k].imshow(tgt, cmap="gray_r", interpolation="nearest")
    ax[1, k].imshow(mat, cmap="gray_r", interpolation="nearest")
    rgb = np.ones(mat.shape + (3,))
    rgb[mat & tgt] = (.2, .7, .3); rgb[~mat & tgt] = (.9, .2, .2); rgb[mat & ~tgt] = (.2, .3, .9)
    ax[2, k].imshow(rgb, interpolation="nearest")
    iou = float((raw[k, 0] & raw[k, 1]).sum() / max(1, (raw[k, 0] | raw[k, 1]).sum()))
    ax[0, k].set_title(f"frame {f}\nIoU {iou:.2f}", fontsize=7)
    for a in ax[:, k]:
        a.set_xticks([]); a.set_yticks([])
for r, name in enumerate(["target", "matter", "diff"]):
    ax[r, 0].set_ylabel(name, fontsize=8)
fig.tight_layout()
fig.savefig(base + ".png", dpi=100)
print("wrote", base + ".png")

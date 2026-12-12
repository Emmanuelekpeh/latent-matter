import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
d = json.loads((here / "physics_snap.json").read_text())
N = d["N"]
runs = d["runs"]
steps = ["0", "10", "40", "80", "150"]
fig, ax = plt.subplots(len(runs), len(steps), figsize=(2.2 * len(steps), 2.4 * len(runs)))
for r, (name, snaps) in enumerate(runs.items()):
    for k, s in enumerate(steps):
        g = np.array(snaps[s], np.float32).reshape(N, N, N)  # index [z][y][x]
        img = g.max(axis=0)  # project along z -> (y, x)
        ax[r, k].imshow(img[::-1], cmap="gray_r", interpolation="nearest", vmin=0, vmax=1)
        ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
        ax[r, k].set_title(f"step {s}  V={int(g.sum())}", fontsize=8)
    ax[r, 0].set_ylabel(name, fontsize=8)
fig.suptitle("walk pose (8cm, limbs>=1.5 vox) free-running in the simulator: x horizontal, y vertical (max over z)", fontsize=8)
fig.tight_layout()
fig.savefig(here / "physics_snap.png", dpi=110)
print("wrote", here / "physics_snap.png")

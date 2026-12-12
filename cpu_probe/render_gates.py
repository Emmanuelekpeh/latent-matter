"""Side-view montage of the real MotionBricks jump / duck chunks the arena uses (via the running sidecar's /chain endpoints with joints:true), drawn against the obstacle.
Frames are every 3rd emitted frame of the behaviour chunks, x = forward (m), y = height (m). Nothing is simulated: the joint positions are what the sidecar returned.
    .cpu-venv\\Scripts\\python.exe render_gates.py [--url http://127.0.0.1:8766] [--out gates.png]"""
import argparse
import json
import sys
import urllib.request

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
from voxelize_probe import BONES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8766")
ap.add_argument("--out", default="gates.png")
a = ap.parse_args()


def post(path, body):
    r = urllib.request.Request(a.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())


def chain(recipe, u, hurdle=None, bar=None):
    s = post("/chain/start", {"context": {"clip": "walk", "start": 40}, "fid": "thin"})
    sid, names, frames = s["session"], None, []
    steps = [("walk", 100, 1.1, 8)] * 2 + recipe
    for i, (clip, frame, dx, tokens) in enumerate(steps):
        d = post("/chain/step", {"session": sid, "target": {"clip": clip, "frame": frame, "dx": dx, "dz": 0, "yaw": 0}, "tokens": tokens, "joints": True})
        names = d["joint_names"]
        if i >= 1:
            frames += [np.array(f) for f in d["joints"]]
    post("/chain/end", {"session": sid})
    return names, frames


def draw(ax, names, frames, hurdle=None, bar=None, title=""):
    idx = {n: i for i, n in enumerate(names)}
    sel = frames[::3]
    for k, f in enumerate(sel):
        col = plt.cm.viridis(k / max(1, len(sel) - 1))
        for p, q, _ in BONES:
            ax.plot([f[idx[p], 0], f[idx[q], 0]], [f[idx[p], 1], f[idx[q], 1]], color=col, lw=1.1, alpha=.85)
    if hurdle:
        ax.add_patch(Rectangle((hurdle[0] - .05, 0), .1, hurdle[1], color="#ffd166", alpha=.9))
        ax.text(hurdle[0], hurdle[1] + .05, f"hurdle {hurdle[1]} m", ha="center", fontsize=8)
    if bar:
        ax.add_patch(Rectangle((bar[0] - .05, bar[1]), .1, .08, color="#a78bfa"))
        ax.plot([bar[0], bar[0]], [bar[1], 2.4], color="#a78bfa", lw=1, ls=":")
        ax.text(bar[0], bar[1] + .15, f"bar bottom {bar[1]} m", ha="center", fontsize=8)
    ax.axhline(0, color="gray", lw=.8)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=10); ax.set_xlabel("forward (m)"); ax.set_ylabel("height (m)")
    ax.set_ylim(-0.1, 2.3)


J75, BEND = "hurdle_jump", "duck"
fig, axs = plt.subplots(2, 1, figsize=(15, 8.5))
u = 1.6
D = min(1.8, max(1.2, u - .1))
names, fr = chain([(J75, 61, D, 6), (J75, 71, 1.4, 6), ("walk", 100, 1.1, 6)], u)
# the obstacle sits u metres ahead of the root at the START of the behaviour chunk = the last frame of the 2nd walk chunk (28 emitted frames after the 1st walk chunk's)
x_beh = fr[28 - 1][0][0]
draw(axs[0], names, fr[28 - 1:], hurdle=(x_beh + u, 0.6), title=f"hurdle jump (0.6 m), start distance {u} m, apex step D={D:.1f}: every 3rd frame, dark = early, bright = late")
D2 = 1.4
names, fr2 = chain([(BEND, 66, D2, 8), ("walk", 100, 1.1, 6)], u)
x_beh2 = fr2[28 - 1][0][0]
draw(axs[1], names, fr2[28 - 1:], bar=(x_beh2 + u, 1.6), title=f"duck under a bar (bottom 1.6 m), start distance {u} m, D={D2}")
plt.tight_layout(); plt.savefig(a.out, dpi=110)
print("saved", a.out)



"""Call the running sidecar and render the returned frames (front + side max-projections) so they can be looked at."""
import base64
import json
import sys
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

N = 28


def gen(req, port=8766):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/generate", json.dumps(req).encode(), {"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(r, timeout=120).read())
    v = np.frombuffer(base64.b64decode(d["data"]), np.uint8).reshape(d["frames"], N, N, N)  # [f, z, y, x]
    return d, v


cases = {
    "walk_to_sit": {"context": {"clip": "walk", "start": 60}, "target": {"clip": "sit_on_chair", "frame": 40, "dx": 0.6}, "tokens": 12, "fid": "thin"},
    "idle_to_walk_1m": {"context": {"clip": "idle", "start": 40}, "target": {"clip": "walk", "frame": 60, "dx": 1.0}, "tokens": 10, "fid": "chunky"},
    "walk_to_jump": {"context": {"clip": "walk", "start": 60}, "target": {"clip": "jump_over_obstacle", "frame": 60, "dx": 1.0}, "tokens": 12, "fid": "thin"},
}
for name, req in cases.items():
    d, v = gen(req)
    F = d["frames"]
    idx = np.linspace(0, F - 1, 10).astype(int)
    fig, ax = plt.subplots(2, len(idx), figsize=(1.9 * len(idx), 4.4))
    for k, f in enumerate(idx):
        g = v[f]  # [z,y,x]
        ax[0, k].imshow(g.any(axis=0)[::-1], cmap="gray_r", interpolation="nearest")  # x horizontal, y up (collapse z)
        ax[1, k].imshow(g.any(axis=2)[::-1], cmap="gray_r", interpolation="nearest")  # z horizontal, y up (collapse x)
        ax[0, k].set_title(f"f{f} V{int(g.sum())}", fontsize=7)
        for a in ax[:, k]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("front", fontsize=8); ax[1, 0].set_ylabel("side", fontsize=8)
    fig.suptitle(f"{name}: {F} frames, gen {d['gen_ms']} ms, vox {d['vox_ms']} ms, volumes {d['volumes'][0]}..{d['volumes'][-1]}", fontsize=9)
    fig.tight_layout()
    out = f"stream_{name}.png"
    fig.savefig(out, dpi=100)
    # frame-to-frame IoU (how continuous is the stream?)
    ious = [float((v[i] & v[i + 1]).sum() / max(1, (v[i] | v[i + 1]).sum())) for i in range(F - 1)]
    print(name, "frames", F, "gen_ms", d["gen_ms"], "vox_ms", d["vox_ms"], "consecutive IoU min/mean", round(min(ious), 3), round(float(np.mean(ious)), 3), "->", out)

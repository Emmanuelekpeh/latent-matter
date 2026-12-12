"""Calibrate the obstacle model on the REAL mocap: for each jump clip, the largest hurdle thickness (half T) at height h that the original motion clears, and the same
for the real bend-down clips vs an overhead bar. Margin = lowest (jump) / highest (duck) body point inside the footprint relative to the obstacle.
    .cpu-venv\\Scripts\\python.exe clip_clearance_probe.py"""
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S  # noqa: E402
from probe_cpu import qinv, qrot  # noqa: E402

eng = S.Engine(2, all_clips=True, learned_dir=r"C:\nonexistent")
J = S.J
for r_j in (0.03, 0.06):
    rad = np.full(30, r_j, np.float32); rad[J["Head"]] = 0.10
    print(f"\n=== joint radius {r_j} m (head 0.10)")
    for n in sorted(eng.clips):
        if not n.startswith(("jump_over", "neutral_avoid")):
            continue
        c = eng.clips[n]; enc = c["enc"]; w = c["world"]
        ap, aq = enc.alignment(w[0])
        p = qrot(qinv(aq), w[..., :3] - ap)[:, enc.m2p]
        x, y = p[..., 0], p[..., 1]
        if n.startswith("jump"):
            h = 0.75 if "0_75" in n else 0.5
            res = []
            for T in (0.02, 0.05, 0.10, 0.15):
                best = max((((y - rad - h)[np.abs(x - xh) < T + rad].min() if (np.abs(x - xh) < T + rad).any() else np.inf), xh) for xh in np.arange(1.0, 6.0, 0.02))
                res.append(f"T={T:.2f}: margin {best[0]:+.2f} at x={best[1]:.2f}")
            print(f"  {n[:48]:48s} h={h}: " + " | ".join(res))
        else:
            res = []
            for T in (0.02, 0.05, 0.10, 0.15):
                for cc in (1.25, 1.35):
                    best = max((((cc - (y + rad))[np.abs(x - xh) < T + rad].min() if (np.abs(x - xh) < T + rad).any() else np.inf), xh) for xh in np.arange(0.5, 4.0, 0.02))
                    res.append(f"T={T:.2f},C={cc}: {best[0]:+.2f}@{best[1]:.2f}")
            print(f"  {n[:48]:48s}: " + " | ".join(res))

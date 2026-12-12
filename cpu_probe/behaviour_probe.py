"""Measure the real jump / duck clips: when does the body leave the ground, where is the apex, how far does it travel, how low does the head get.
Positions are in the clip's own aligned frame (origin = hips ground position of frame 0, forward = +x), metres.
    .cpu-venv\\Scripts\\python.exe behaviour_probe.py"""
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S  # noqa: E402
from probe_cpu import qinv, qrot  # noqa: E402

eng = S.Engine(4, all_clips=True, learned_dir=r"C:\nonexistent")
names = [n for n in sorted(eng.clips) if n.startswith(("jump_over", "neutral_avoid", "crouch_ff", "crouch_idle"))]
J = S.J
for n in names:
    c = eng.clips[n]; enc = c["enc"]; w = c["world"]
    ap, aq = enc.alignment(w[0])
    pts = qrot(qinv(aq), w[..., :3] - ap)[:, enc.m2p]  # (T,30,3)
    foot = np.minimum(pts[:, J["LeftToeBase"], 1], pts[:, J["RightToeBase"], 1])
    ankle = np.minimum(pts[:, J["LeftFoot"], 1], pts[:, J["RightFoot"], 1])
    head = pts[:, J["Head"], 1]
    hips = pts[:, 0]
    ground = np.percentile(foot, 5)
    air = np.where(foot - ground > 0.12)[0]
    print(f"\n{n}: {len(pts)} frames, travel x {hips[-1, 0] - hips[0, 0]:.2f} m, z {hips[-1, 2]:.2f} m, hips y {hips[:, 1].min():.2f}-{hips[:, 1].max():.2f}, head y {head.min():.2f}-{head.max():.2f}, lowest foot {ground:.2f}")
    if len(air) > 3:
        a0, a1 = air[0], air[-1]
        ap_ = int(np.argmax(foot))
        print(f"   airborne frames {a0}..{a1} ({(a1 - a0) / 30:.2f} s), apex frame {ap_}: foot clearance {foot[ap_] - ground:.2f} m, hips x at takeoff {hips[a0, 0]:.2f} apex {hips[ap_, 0]:.2f} landing {hips[a1, 0]:.2f}")
    low = np.where(head < head.max() - 0.35)[0]
    if len(low) > 3:
        print(f"   head >0.35 m below its max during frames {low[0]}..{low[-1]} (hips x {hips[low[0], 0]:.2f}..{hips[low[-1], 0]:.2f}), lowest head {head[low].min():.2f} m at frame {low[np.argmin(head[low])]}")

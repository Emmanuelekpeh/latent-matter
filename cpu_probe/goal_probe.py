"""Why does the sidecar pipeline (placed target pose as the goal) score below the torch eval (goal = a frame of MotionBricks' own stream)?
For held-out streams: learned IoU vs MotionBricks with (A) deployment inputs, (B) placed goal voxels + MotionBricks' achieved goal root, (C) MotionBricks' frame-g voxels + root
(what training used). Also the distance between the placed target root and MotionBricks' achieved root at the goal frame.
    .cpu-venv\\Scripts\\python.exe goal_probe.py [--cap 40]"""
import argparse
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import lm_data as D  # noqa: E402
import mb_sidecar as S  # noqa: E402
from probe_cpu import qinv, qrot  # noqa: E402
from voxelize_probe import body_points  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cap", type=int, default=40)
ap.add_argument("--dir", default=None)
a = ap.parse_args()
eng = S.Engine(6, all_clips=True, learned_dir=a.dir)
bits, stream, t_all, streams, first, clips = D.load()
sp = D.splits(streams, clips)
res = {k: [] for k in "ABC"}; dgoal = []
for sid in sorted(sp["val"])[: a.cap]:
    q = streams[sid]["req"]; cx, tg, tok = q["context"], q["target"], q["tokens"]
    c = eng.clips[cx["clip"]]; enc = c["enc"]; ctx = c["world"][cx["start"]:cx["start"] + 4]
    tw = eng.place_target(enc, ctx[3], tg["clip"], tg["frame"], tg["dx"], tg["dz"])
    ap_, aq = enc.alignment(ctx[3])
    pts = qrot(qinv(aq), np.concatenate([ctx, tw[None]])[..., :3] - ap_)[:, enc.m2p]
    y0 = float(pts[..., 1].min()) - S.GROUND_ROW * S.VOXEL
    vox = S.voxelize_ego(pts, y0, "thin")
    mroot, P, _ = eng.generate(cx["clip"], cx["start"], tg["clip"], tg["frame"], tok, tg["dx"], tg["dz"])
    real = S.voxelize_ego(np.stack([body_points(P[f], mroot[f]) for f in range(len(P))]), y0, "thin").astype(bool)
    g = 4 * (tok - 1)
    dgoal.append(float(np.linalg.norm((pts[4, 0] - mroot[g])[[0, 2]]) * 100))
    for k, (gv, gr) in {"A": (vox[4], pts[4, 0]), "B": (vox[4], mroot[g]), "C": (real[g].astype(np.uint8), mroot[g])}.items():
        fr, _, _ = eng.learned.rollout(vox[:4], gv, pts[:4, 0], gr, tok)
        res[k] += (((fr[4:] & real[4:]).sum(1)) / np.maximum(1, (fr[4:] | real[4:]).sum(1))).tolist()
print(f"{a.cap} held-out streams; placed target root vs MotionBricks achieved root at the goal frame: mean {np.mean(dgoal):.1f} cm (median {np.median(dgoal):.1f})")
for k, name in [("A", "deployment (placed goal voxels + placed goal root)"), ("B", "placed goal voxels + achieved goal root"), ("C", "achieved goal voxels + achieved goal root (training-style)")]:
    print(f"  {k} {name}: IoU {np.mean(res[k]):.3f}")

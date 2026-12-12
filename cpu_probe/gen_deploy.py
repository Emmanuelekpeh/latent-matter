"""dataset3 = dataset2's 900 streams re-voxelized with the exact inputs the sidecar /learned endpoint has at deployment time:
  frames 0..3 of every stream = the TRUE clip context frames (dataset2 holds MotionBricks' own 2-3 cm off reproduction of them),
  frames 4.. = MotionBricks' generated frames, all in the deployment grid (one vertical offset y0 = lowest point of context + placed goal pose),
  goal = the PLACED target pose voxelized in that grid (dataset2 used MotionBricks' achieved frame g), goal root = the placed target root.
Same stream ids / order / frame counts as dataset2. Writes dataset3/part{N}.npz+json (same format as dataset2) and dataset3/deploy_part{N}.npz {sid, goal_bits [S,2744], goal_root [S,3]}.
    .cpu-venv\\Scripts\\python.exe gen_deploy.py --part 0   (and --part 1, in parallel)"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S  # noqa: E402
from probe_cpu import qinv, qrot  # noqa: E402
from voxelize_probe import body_points  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--part", type=int, required=True)
ap.add_argument("--threads", type=int, default=3)
a = ap.parse_args()
src = HERE / "dataset2" / f"part{a.part}.npz"
meta = json.loads(src.with_suffix(".json").read_text())
old = np.load(src)
out = HERE / "dataset3"
out.mkdir(exist_ok=True)
eng = S.Engine(a.threads, all_clips=True, learned_dir=str(HERE / "no_learned_here"))
roots_old = np.load(HERE / "dataset2" / "roots.npz")
first = {}
for i, s in enumerate(old["stream"]):
    first.setdefault(int(s), i)
bits, sid_l, t_l, roots, goal_bits, goal_root, sids = [], [], [], [], [], [], []
t0 = time.time()
diff_ctx = []
for k, s in enumerate(meta["streams"]):
    q = s["req"]; cx, tg, tok = q["context"], q["target"], q["tokens"]
    c = eng.clips[cx["clip"]]; enc = c["enc"]; ctx = c["world"][cx["start"]:cx["start"] + 4]
    tw = eng.place_target(enc, ctx[3], tg["clip"], tg["frame"], tg["dx"], tg["dz"])
    ap_, aq = enc.alignment(ctx[3])
    pts5 = qrot(qinv(aq), np.concatenate([ctx, tw[None]])[..., :3] - ap_)[:, enc.m2p]
    y0 = float(pts5[..., 1].min()) - S.GROUND_ROW * S.VOXEL
    mroot, P, _ = eng.generate(cx["clip"], cx["start"], tg["clip"], tg["frame"], tok, tg["dx"], tg["dz"])
    T = s["frames"]
    if len(mroot) != T:
        raise RuntimeError(f"stream {s['stream']}: frame count mismatch")
    pts = np.stack([body_points(P[f], mroot[f]) for f in range(T)])
    pts[:4] = pts5[:4]  # the true context replaces the model's reproduction of it
    vox = S.voxelize_ego(np.concatenate([pts, pts5[4:5]]), y0, "thin")
    r = mroot.astype(np.float32).copy(); r[:4] = pts5[:4, 0]
    diff_ctx.append(float(np.linalg.norm(mroot[:4] - pts5[:4, 0], axis=1).mean() * 100))
    bits.append(np.packbits(vox[:T], axis=1)); goal_bits.append(np.packbits(vox[T])); goal_root.append(pts5[4, 0]); sids.append(s["stream"])
    sid_l += [s["stream"]] * T; t_l += list(range(T)); roots.append(r)
    if (k + 1) % 50 == 0:
        print(f"part {a.part}: {k + 1}/{len(meta['streams'])} streams {time.time() - t0:.0f}s", flush=True)
np.savez(out / f"part{a.part}.npz", bits=np.concatenate(bits), stream=np.array(sid_l, np.int32), t=np.array(t_l, np.int16), root=np.concatenate(roots))
shutil.copy(src.with_suffix(".json"), out / f"part{a.part}.json")
np.savez(out / f"deploy_part{a.part}.npz", sid=np.array(sids, np.int32), goal_bits=np.stack(goal_bits), goal_root=np.stack(goal_root).astype(np.float32))
print(f"part {a.part} DONE {len(sids)} streams, {len(sid_l)} frames in {time.time() - t0:.0f}s; mean |MotionBricks context reproduction - true context| = {np.mean(diff_ctx):.2f} cm", flush=True)

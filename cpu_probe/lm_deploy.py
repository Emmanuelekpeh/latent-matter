"""One loader for the motion-model trainer / evaluator that gives them the SAME view of the data as the sidecar /learned endpoint has at deployment.
  data='dataset3' (default): frames 0..3 = true clip context, goal = the placed target pose, everything in the deployment grid (gen_deploy.py, encode_dataset3.py).
  data='dataset2': the original data (goal = MotionBricks' achieved frame g); kept for comparison.
Returns a dict: bits, stream, t_all, streams, first, clips, Z [F,L] raw latents, R [F,3] roots (aligned frame, m), G [S,L] goal latents, GR [S,3] goal roots, gidx {stream id -> row of G/GR}."""
import numpy as np

import lm_data as D


def load(data="dataset3"):
    bits, stream, t_all, streams, first, clips = D.load(data)
    if data == "dataset2":
        rz = np.load(D.HERE / "dataset2" / "roots.npz")
        if not (np.array_equal(rz["stream"], stream) and np.array_equal(rz["t"], t_all)):
            raise RuntimeError("dataset2/roots.npz is not aligned with the dataset (rerun gen_roots.py)")
        Z, R = np.load(D.HERE / "pose_latents.npz")["Z"], rz["root"].astype(np.float32)
        sids = sorted(streams)
        gidx = {s: i for i, s in enumerate(sids)}
        g = {s: first[s] + 4 * (streams[s]["req"]["tokens"] - 1) for s in sids}
        G, GR = np.stack([Z[g[s]] for s in sids]), np.stack([R[g[s]] for s in sids])
        return dict(bits=bits, stream=stream, t_all=t_all, streams=streams, first=first, clips=clips, Z=Z, R=R, G=G, GR=GR, gidx=gidx)
    parts = sorted((D.HERE / data).glob("part*.npz"))
    R = np.concatenate([np.load(p)["root"] for p in parts]).astype(np.float32)
    lat = np.load(D.HERE / data / "latents.npz")
    Z, G, gs = lat["Z"], lat["G"], lat["gsid"]
    dep = [np.load(p) for p in sorted((D.HERE / data).glob("deploy_part*.npz"))]
    dsid, GR = np.concatenate([d["sid"] for d in dep]), np.concatenate([d["goal_root"] for d in dep])
    if not np.array_equal(dsid, gs) or len(Z) != len(R) or len(Z) != len(stream):
        raise RuntimeError(f"{data}: latents / roots / goals are not aligned (rerun encode_dataset3.py)")
    return dict(bits=bits, stream=stream, t_all=t_all, streams=streams, first=first, clips=clips, Z=Z, R=R, G=G, GR=GR, gidx={int(s): i for i, s in enumerate(gs)})

"""Can a LEARNED motion model (ridge regression on pose-latents, trained on MotionBricks streams) reproduce MotionBricks motion on HELD-OUT streams
with no per-frame target? Inputs per step: current latent, velocity, goal latent minus current, time-to-go (the 'command': where to end up and when).
Closed-loop rollout from the 2 first frames; compare decoded voxels with the real stream. Baselines: hold still, linear blend to the goal.
Needs pose_model_fit.npz (pose_model_test.py).    python motion_model_test.py [k]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
N = 28
K = int(sys.argv[1]) if len(sys.argv) > 1 else 32
X = np.load(HERE / "dataset/frames.npy")
meta = json.loads((HERE / "dataset/meta.json").read_text())
fit = np.load(HERE / "pose_model_fit.npz")
mu, V, test_streams = fit["mu"], fit["V"][:, :K], set(fit["test_streams"].tolist())
st = np.array([m["stream"] for m in meta["frames"]])
S = meta["streams"]
Z = (X.astype(np.float32) - mu) @ V  # all frames -> latents


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return (a & b).sum(-1) / np.maximum(1, (a | b).sum(-1))


def decode(z):
    return (mu + z @ V.T) > .5


# per-stream latent trajectories
traj = {}
off = 0
for s in S:
    traj[s["stream"]] = (Z[off:off + s["frames"]], off)
    off += s["frames"]
goal_t = {s["stream"]: 4 * (s["req"]["tokens"] - 1) for s in S}  # MotionBricks puts the target pose at frame 4(n-1)


def feats(z, zp, zg, tau):
    return np.concatenate([z, z - zp, zg - z, [tau, tau * tau, 1.0]])


def build(streams):
    A, Y = [], []
    for sid in streams:
        z, _ = traj[sid]
        g = goal_t[sid]
        zg = z[g]
        for t in range(1, len(z) - 1):
            A.append(feats(z[t], z[t - 1], zg, (g - t) / 30.0))
            Y.append(z[t + 1] - z[t])
    return np.array(A), np.array(Y)


tr_ids = [s["stream"] for s in S if s["stream"] not in test_streams]
te_ids = [s["stream"] for s in S if s["stream"] in test_streams]
A, Y = build(tr_ids)
lam = 1e-1
W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)
print(f"k={K} latent dims; train steps {len(A)}; held-out streams {len(te_ids)}; one-step latent R2 on held-out: ", end="")
At, Yt = build(te_ids)
pred = At @ W
print(f"{1 - ((pred - Yt) ** 2).sum() / ((Yt - Yt.mean(0)) ** 2).sum():.3f} (zero-velocity guess R2 = {1 - ((0 - Yt) ** 2).sum() / ((Yt - Yt.mean(0)) ** 2).sum():.3f})")

rows = {"learned": [], "hold": [], "blend": [], "oracle_decode": []}
per_stream = []
for sid in te_ids:
    z, o = traj[sid]
    g = goal_t[sid]
    T = len(z)
    zg = z[g]
    real = X[o:o + T]
    zl = [z[0], z[1]]
    for t in range(1, T - 1):  # closed loop: feed back its own prediction
        zl.append(zl[-1] + feats(zl[-1], zl[-2], zg, (g - t) / 30.0) @ W)
    zl = np.array(zl)
    blend = np.array([z[0] + (z[min(t, g)] * 0 + (zg - z[0])) * min(1.0, t / g) for t in range(T)])
    il = iou(decode(zl), real)
    ih = iou(decode(np.repeat(z[:1], T, 0)), real)
    ib = iou(decode(blend), real)
    io = iou(decode(z), real)  # best possible with this pose model (decode the true latents)
    rows["learned"].append(il); rows["hold"].append(ih); rows["blend"].append(ib); rows["oracle_decode"].append(io)
    per_stream.append((sid, S[sid]["ctx"], S[sid]["tgt"], il.mean(), ib.mean(), ih.mean(), il[g:].mean() if g < T else np.nan))
for name in ["oracle_decode", "learned", "blend", "hold"]:
    a = np.concatenate(rows[name])
    print(f"  {name:14s} mean IoU vs real MotionBricks frames {a.mean():.3f}  p10 {np.percentile(a, 10):.3f}  (frames {len(a)})")
ps = np.array([(p[3], p[4], p[5]) for p in per_stream])
print(f"  per-stream: learned beats linear-blend in {np.mean(ps[:, 0] > ps[:, 1]):.2f} of held-out streams; beats hold-still in {np.mean(ps[:, 0] > ps[:, 2]):.2f}")
# by clip pair
print("  by (ctx > tgt): learned vs blend (mean IoU)")
for c in ["walk", "jump_over_obstacle", "sit_on_chair", "idle"]:
    for t in ["walk", "jump_over_obstacle", "sit_on_chair", "idle"]:
        sel = [p for p in per_stream if p[1] == c and p[2] == t]
        if sel:
            print(f"    {c[:6]:6s}>{t[:6]:6s} n={len(sel)}  learned {np.mean([p[3] for p in sel]):.2f}  blend {np.mean([p[4] for p in sel]):.2f}  hold {np.mean([p[5] for p in sel]):.2f}")
# picture: three held-out streams, real vs learned rollout vs blend
pick = [per_stream[i][0] for i in np.linspace(0, len(per_stream) - 1, 4).astype(int)]
fig, ax = plt.subplots(len(pick) * 3, 9, figsize=(13, 2.0 * len(pick) * 3))
for r, sid in enumerate(pick):
    z, o = traj[sid]; T = len(z); g = goal_t[sid]; zg = z[g]
    zl = [z[0], z[1]]
    for t in range(1, T - 1):
        zl.append(zl[-1] + feats(zl[-1], zl[-2], zg, (g - t) / 30.0) @ W)
    zl = np.array(zl)
    zb = np.array([z[0] + (zg - z[0]) * min(1.0, t / g) for t in range(T)])
    for c, t in enumerate(np.linspace(0, T - 1, 9).astype(int)):
        for q, (lab, m) in enumerate([("real", X[o + t].astype(bool)), ("learned", decode(zl[t])), ("blend", decode(zb[t]))]):
            a = ax[r * 3 + q, c]
            a.imshow(m.reshape(N, N, N).any(axis=0)[::-1], cmap="gray_r", interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            if c == 0:
                a.set_ylabel(f"{lab}\n{S[sid]['ctx'][:4]}>{S[sid]['tgt'][:4]}", fontsize=6)
            if q == 0:
                a.set_title(f"t={t}", fontsize=6)
fig.tight_layout()
fig.savefig(HERE / "motion_model_rollouts.png", dpi=90)
print("wrote motion_model_rollouts.png")

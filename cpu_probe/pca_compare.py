"""Fair linear baseline on dataset2 (38 clips): PCA with the same latent size as the AE, same train/val/unseen-clip splits and metric (IoU at a val-chosen threshold).
Fit on a random subsample of train frames (RAM). Compare with train_pose_ae.py's FINAL line.   python pca_compare.py [--k 64] [--fit-frames 8000]"""
import argparse

import numpy as np

import lm_data as D

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=64)
ap.add_argument("--fit-frames", type=int, default=8000)
a = ap.parse_args()
rng = np.random.default_rng(3)
bits, stream, t, streams, first, clips = D.load()
sp = D.splits(streams, clips)
tr = np.where(np.isin(stream, list(sp["train"])))[0]
va = np.where(np.isin(stream, list(sp["val"])))[0]
nframes = np.array([streams[int(s)]["frames"] for s in stream])
un = np.where(np.isin(stream, [s for s in sp["unseen"] if streams[s]["tgt"] in sp["holdout_clips"] and streams[s]["ctx"] not in sp["holdout_clips"]]) & (t >= nframes - 8))[0]
fit = rng.choice(tr, size=min(a.fit_frames, len(tr)), replace=False)
X = D.unpack(bits, fit)
mu = X.mean(0)
A = X - mu
del X
Om = rng.standard_normal((A.shape[1], a.k + 24)).astype(np.float32)
Q, _ = np.linalg.qr(A @ Om)
for _ in range(2):
    Q, _ = np.linalg.qr(A.T @ Q)
    Q, _ = np.linalg.qr(A @ Q)
_, s, Vt = np.linalg.svd(Q.T @ A, full_matrices=False)
V = Vt[: a.k].T.copy()
del A, Q


def recon(idx):
    out = []
    for i in range(0, len(idx), 512):
        x = D.unpack(bits, idx[i:i + 512])
        out.append((x, (x - mu) @ V @ V.T + mu))
    return out


def score(idx, thr):
    v = []
    for x, r in recon(idx):
        v.append(D.iou(r > thr, x > .5))
    return np.concatenate(v)


vsub = va[:: max(1, len(va) // 1500)]
best = max((score(vsub, th).mean(), th) for th in (.2, .25, .3, .35, .4, .5))
thr = best[1]
v, u = score(va, thr), score(un, thr)
print(f"PCA k={a.k} (fit on {len(fit)} train frames), thr {thr}: held-out streams IoU mean {v.mean():.3f} p10 {np.percentile(v, 10):.3f} ({len(v)} frames) | UNSEEN CLIPS target-region IoU mean {u.mean():.3f} p10 {np.percentile(u, 10):.3f} ({len(u)} frames)")

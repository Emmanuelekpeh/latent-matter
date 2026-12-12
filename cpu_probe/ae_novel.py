"""Can the learned pose decoder create NEW poses? Latent interpolation between held-out real poses (different streams) and Gaussian latent samples.
Scores: single-piece share (a body should be one connected piece), pieces, volume vs real, IoU to the nearest REAL training frame (novelty).
Renders front-view images.   .torch-cpu\\Scripts\\python.exe ae_novel.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

import lm_data as D
from lm_models import PoseAE

rng = np.random.default_rng(11)
bits, stream, t, streams, first, clips = D.load()
sp = D.splits(streams, clips)
ck = torch.load("pose_ae.pt")
ae = PoseAE(ck["latent"], ck["width"]); ae.load_state_dict(ck["state"]); ae.eval()
thr = ck["thr"]
Z = np.load("pose_latents.npz")["Z"]
tr = np.where(np.isin(stream, list(sp["train"])))[0]
va = np.where(np.isin(stream, list(sp["val"])))[0]
Ztr = Z[tr]
nn_sub = tr[:: 4]  # nearest-real-frame search over a quarter of the training frames (latent distance, then voxel IoU)
Zn = Z[nn_sub]


def decode(z):
    with torch.no_grad():
        return (torch.sigmoid(ae.decode(torch.from_numpy(np.asarray(z, np.float32)).view(-1, ck["latent"]))) > thr).flatten(1).numpy()


def pieces(m):
    lab, n = ndimage.label(m.reshape(D.N, D.N, D.N), structure=np.ones((3, 3, 3)))
    if n == 0:
        return 0, 0, 0.0
    sz = np.bincount(lab.ravel())[1:]
    return int(m.sum()), n, float(sz.max() / m.sum())


def nearest_iou(m, z):
    j = int(((Zn - z) ** 2).sum(1).argmin())
    real = D.unpack(bits, np.array([nn_sub[j]]))[0] > .5
    return float(D.iou(m, real))


def summarize(name, ms, zs):
    st = np.array([pieces(m) for m in ms])
    ni = np.array([nearest_iou(m, z) for m, z in zip(ms, zs)])
    print(f"[{name}] n={len(ms)} mean volume {st[:, 0].mean():.0f}, single-piece (largest piece >= 95% of voxels) {np.mean(st[:, 2] >= .95):.2f}, mean pieces {st[:, 1].mean():.1f}, empty {np.mean(st[:, 0] == 0):.2f}, IoU to nearest real training frame {ni.mean():.3f}")
    return st, ni


real_idx = rng.choice(tr, 300, replace=False)
real_ms = D.unpack(bits, real_idx) > .5
rst = np.array([pieces(m) for m in real_ms])
print(f"[reference: real frames] mean volume {rst[:, 0].mean():.0f}, single-piece {np.mean(rst[:, 2] >= .95):.2f}, mean pieces {rst[:, 1].mean():.1f}")
rec = decode(Z[real_idx])
rrst = np.array([pieces(m) for m in rec])
print(f"[reference: AE reconstructions of real frames] mean volume {rrst[:, 0].mean():.0f}, single-piece {np.mean(rrst[:, 2] >= .95):.2f}, mean pieces {rrst[:, 1].mean():.1f}")
# interpolations between held-out poses of two different streams
pairs = [(int(rng.choice(va)), int(rng.choice(va))) for _ in range(40)]
ims, izs = [], []
for ia, ib in pairs:
    for al in (.25, .5, .75):
        z = Z[ia] + al * (Z[ib] - Z[ia]); izs.append(z)
ims = decode(np.array(izs))
summarize("interpolation between two held-out poses (alpha .25/.5/.75)", ims, izs)
# extrapolation (new, further than either pose)
ezs = []
for ia, ib in pairs:
    for al in (-.3, 1.3):
        ezs.append(Z[ia] + al * (Z[ib] - Z[ia]))
ems = decode(np.array(ezs))
summarize("extrapolation (alpha -0.3 / 1.3)", ems, ezs)
# Gaussian samples with the training latent covariance
mu, cov = Ztr.mean(0), np.cov(Ztr.T)
Lc = np.linalg.cholesky(cov + 1e-6 * np.eye(len(mu)))
gz = [mu + Lc @ rng.standard_normal(len(mu)) * 0.8 for _ in range(120)]
gms = decode(np.array(gz))
summarize("Gaussian latent samples (0.8 sigma)", gms, gz)
# image: 4 interpolation rows, 2 extrapolation rows, 3 gaussian rows
cols = 9
fig, ax = plt.subplots(9, cols, figsize=(1.5 * cols, 1.8 * 9))
for r in range(4):
    ia, ib = pairs[r]
    for c, al in enumerate(np.linspace(0, 1, cols)):
        m = decode(Z[ia] + al * (Z[ib] - Z[ia]))[0] if 0 < al < 1 else (D.unpack(bits, np.array([ia if al == 0 else ib]))[0] > .5)
        ax[r, c].imshow(m.reshape(D.N, D.N, D.N).any(axis=0)[::-1], cmap="gray_r", interpolation="nearest")
        ax[r, c].set_title(("real A" if al == 0 else "real B" if al == 1 else f"a={al:.2f}"), fontsize=6)
for r in range(2):
    for c in range(cols):
        m = ems[(r * cols + c) % len(ems)]
        ax[4 + r, c].imshow(m.reshape(D.N, D.N, D.N).any(axis=0)[::-1], cmap="gray_r", interpolation="nearest"); ax[4 + r, c].set_title("extrap", fontsize=6)
for r in range(3):
    for c in range(cols):
        m = gms[r * cols + c]
        ax[6 + r, c].imshow(m.reshape(D.N, D.N, D.N).any(axis=0)[::-1], cmap="gray_r", interpolation="nearest"); ax[6 + r, c].set_title("gauss", fontsize=6)
for a_ in ax.ravel():
    a_.set_xticks([]); a_.set_yticks([])
fig.tight_layout(); fig.savefig("ae_novel.png", dpi=85)
print("wrote ae_novel.png")

"""Can a LEARNED pose model (linear PCA over 28^3 voxel fields) generalize beyond the poses it saw, and generate new bodies?
Real MotionBricks frames (gen_dataset.py). Splits: random frames (leaky), held-out whole streams, held-out CLIP (jump never seen in training).
Baselines: nearest training frame (pure memorisation).  Then novel poses: latent interpolation / extrapolation / Gaussian samples, rendered for viewing.
    python pose_model_test.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
N = 28
X = np.load(HERE / "dataset/frames.npy")
meta = json.loads((HERE / "dataset/meta.json").read_text())
st = np.array([m["stream"] for m in meta["frames"]])
tt = np.array([m["t"] for m in meta["frames"]])
S = meta["streams"]
ctx = np.array([S[s]["ctx"] for s in st])
tgt = np.array([S[s]["tgt"] for s in st])
nfr = np.array([S[s]["frames"] for s in st])
print("frames", X.shape, "streams", len(S))
rng = np.random.default_rng(5)


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return (a & b).sum(-1) / np.maximum(1, (a | b).sum(-1))


def fit_pca(Xtr, k, iters=2):
    """Randomised SVD (no sklearn). Returns mean, V (d x k), singular values."""
    mu = Xtr.mean(0, dtype=np.float64).astype(np.float32)
    A = (Xtr - mu).astype(np.float32)
    Om = rng.standard_normal((A.shape[1], k + 24)).astype(np.float32)
    Q, _ = np.linalg.qr(A @ Om)
    for _ in range(iters):
        Q, _ = np.linalg.qr(A.T @ Q)
        Q, _ = np.linalg.qr(A @ Q)
    B = Q.T @ A
    _, s, Vt = np.linalg.svd(B, full_matrices=False)
    return mu, Vt[:k].T.copy(), s[:k]


def recon(mu, V, x, k, thr=.5):
    z = (x.astype(np.float32) - mu) @ V[:, :k]
    return (mu + z @ V[:, :k].T) > thr, z


def report(name, Xtr, Xte, mu, V, ks=(8, 16, 32, 64, 128)):
    # nearest training frame in the 64-d latent (memorisation baseline)
    Ztr = (Xtr.astype(np.float32) - mu) @ V[:, :64]
    out = {}
    for k in ks:
        r, _ = recon(mu, V, Xte, k)
        out[k] = iou(r, Xte)
    Zte = (Xte.astype(np.float32) - mu) @ V[:, :64]
    d = ((Zte[:, None, :] - Ztr[None, ::2, :]) ** 2).sum(-1) if len(Zte) * len(Ztr) < 4e7 else None
    if d is None:  # chunk
        nn = np.empty(len(Zte), int)
        for i in range(0, len(Zte), 200):
            nn[i:i + 200] = ((Zte[i:i + 200, None, :] - Ztr[None, ::2, :]) ** 2).sum(-1).argmin(1)
    else:
        nn = d.argmin(1)
    nn_iou = iou(Xtr[::2][nn], Xte)
    print(f"[{name}] n_train {len(Xtr)} n_test {len(Xte)} | nearest-training-frame (memorise) IoU mean {nn_iou.mean():.3f} p10 {np.percentile(nn_iou, 10):.3f}")
    print("    PCA reconstruction IoU, k=" + " ".join(f"{k}:{out[k].mean():.3f}(p10 {np.percentile(out[k], 10):.2f})" for k in ks))
    return out


# ---------- splits ----------
all_streams = np.arange(len(S))
test_streams = rng.choice(all_streams, size=len(S) // 5, replace=False)
is_te_stream = np.isin(st, test_streams)
no_jump = np.array([(S[s]["ctx"] != "jump_over_obstacle" and S[s]["tgt"] != "jump_over_obstacle") for s in all_streams])
print("streams without jump:", int(no_jump.sum()), "of", len(S))
res = {}
# 1. random frames (leaky: neighbouring frames of the same stream are near-duplicates)
perm = rng.permutation(len(X)); cut = int(.8 * len(X))
tr, te = perm[:cut], perm[cut:]
mu, V, sv = fit_pca(X[tr], 128)
res["random"] = report("1 random frames (LEAKY)", X[tr], X[te], mu, V)
# 2. held-out whole streams (new context/target/offset/length combos, same clips)
tr, te = np.where(~is_te_stream)[0], np.where(is_te_stream)[0]
mu, V, sv = fit_pca(X[tr], 128)
res["streams"] = report("2 held-out whole streams", X[tr], X[te], mu, V)
mu2, V2 = mu, V
# 3. held-out CLIP: train only on streams with no jump; test = frames near a jump target (last 8 frames of streams whose target is jump, ctx not jump)
trm = no_jump[st] & ~is_te_stream
tem = (tgt == "jump_over_obstacle") & (ctx != "jump_over_obstacle") & (tt >= nfr - 8)
mu3, V3, _ = fit_pca(X[trm], 128)
res["jump_unseen"] = report("3 UNSEEN CLIP: test = jump poses, training never saw jump", X[trm], X[tem], mu3, V3)
# control for 3: same recipe for a SEEN clip (target walk, held-out streams), trained on the all-clip model
tem_seen = (tgt == "walk") & (ctx != "walk") & (tt >= nfr - 8) & is_te_stream
res["walk_seen"] = report("3b control: walk poses, clip seen in training (held-out streams)", X[~is_te_stream], X[tem_seen], mu2, V2)

# ---------- novel poses ----------
def stats(m):
    lab, n = ndimage.label(m.reshape(N, N, N), structure=np.ones((3, 3, 3)))
    if n == 0:
        return 0, 0, 0.0
    sz = np.bincount(lab.ravel())[1:]
    return int(m.sum()), n, float(sz.max() / m.sum())


k = 32
Ztr = (X[~is_te_stream].astype(np.float32) - mu2) @ V2[:, :k]
Xtr_ = X[~is_te_stream]


def nearest_iou(m):
    z = (m.astype(np.float32) - mu2) @ V2[:, :k]
    best = 0.0
    for i in range(0, len(Ztr), 4000):
        d = ((Ztr[i:i + 4000] - z) ** 2).sum(1)
        j = i + int(d.argmin())
        best = max(best, float(iou(Xtr_[j], m)))
    return best


def decode(z):
    return (mu2 + z @ V2[:, :k].T) > .5


rows = []
pairs = []
cl = ["walk", "jump_over_obstacle", "sit_on_chair", "idle"]
te_idx = np.where(is_te_stream)[0]
for a, b in [("walk", "sit_on_chair"), ("idle", "jump_over_obstacle"), ("walk", "jump_over_obstacle"), ("sit_on_chair", "idle")]:
    ia = te_idx[(tgt[te_idx] == a) & (tt[te_idx] == nfr[te_idx] - 1)]
    ib = te_idx[(tgt[te_idx] == b) & (tt[te_idx] == nfr[te_idx] - 1)]
    if len(ia) and len(ib):
        pairs.append((a, b, int(ia[0]), int(ib[0])))
alphas = [-.3, 0, .2, .4, .5, .6, .8, 1, 1.3]
fig, ax = plt.subplots(len(pairs) + 3, len(alphas), figsize=(1.6 * len(alphas), 1.9 * (len(pairs) + 3)))
inter = []
for r, (a, b, ia, ib) in enumerate(pairs):
    za = (X[ia].astype(np.float32) - mu2) @ V2[:, :k]; zb = (X[ib].astype(np.float32) - mu2) @ V2[:, :k]
    for c, al in enumerate(alphas):
        m = decode(za + al * (zb - za))
        v, ncomp, main = stats(m)
        ni = nearest_iou(m)
        if 0 < al < 1:
            inter.append((v, ncomp, main, ni))
        ax[r, c].imshow(m.reshape(N, N, N).any(axis=0)[::-1], cmap="gray_r", interpolation="nearest")
        ax[r, c].set_title(f"a={al}\nV{v} c{ncomp} nn{ni:.2f}", fontsize=6)
        ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    ax[r, 0].set_ylabel(f"{a[:5]}>{b[:5]}", fontsize=7)
inter = np.array(inter)
print(f"[interpolations between held-out poses, alpha in (0,1)] n={len(inter)} mean volume {inter[:, 0].mean():.0f}, single-piece (main component share>=.95) {np.mean(inter[:, 2] >= .95):.2f}, mean pieces {inter[:, 1].mean():.1f}, mean IoU to the nearest TRAINING frame {inter[:, 3].mean():.3f}")
# Gaussian samples in latent space (a "creative" generator with no input)
cov = np.cov(Ztr.T); mean = Ztr.mean(0)
L = np.linalg.cholesky(cov + 1e-6 * np.eye(k))
gs = []
for r in range(3):
    for c in range(len(alphas)):
        z = mean + L @ rng.standard_normal(k) * (0.9 if r < 2 else 0.6)
        m = decode(z)
        v, ncomp, main = stats(m)
        ni = nearest_iou(m)
        gs.append((v, ncomp, main, ni))
        a_ = ax[len(pairs) + r, c]
        a_.imshow(m.reshape(N, N, N).any(axis=0)[::-1], cmap="gray_r", interpolation="nearest")
        a_.set_title(f"sample V{v} c{ncomp} nn{ni:.2f}", fontsize=6); a_.set_xticks([]); a_.set_yticks([])
    ax[len(pairs) + r, 0].set_ylabel("gauss sample" if r < 2 else "gauss (tighter)", fontsize=7)
gs = np.array(gs)
print(f"[gaussian latent samples] n={len(gs)} mean volume {gs[:, 0].mean():.0f}, single-piece share>=.95: {np.mean(gs[:, 2] >= .95):.2f}, mean pieces {gs[:, 1].mean():.1f}, mean IoU to nearest training frame {gs[:, 3].mean():.3f}")
real = np.array([stats(x.astype(bool)) for x in Xtr_[::40]])
print(f"[reference: real training frames] mean volume {real[:, 0].mean():.0f}, single-piece share>=.95: {np.mean(real[:, 2] >= .95):.2f}, mean pieces {real[:, 1].mean():.1f}")
fig.suptitle("rows 1-4: latent interpolation between held-out real poses (a<0 / a>1 = extrapolation); rows 5-7: Gaussian latent samples. front view. V=voxels c=pieces nn=IoU to nearest training frame", fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "pose_model_novel.png", dpi=95)
np.savez(HERE / "pose_model_fit.npz", mu=mu2, V=V2[:, :64], sv=sv, test_streams=test_streams)
json.dump({k_: {str(kk): float(v.mean()) for kk, v in d.items()} for k_, d in res.items()}, open(HERE / "pose_model_results.json", "w"), indent=1)
print("wrote pose_model_novel.png")

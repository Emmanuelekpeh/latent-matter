import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S
eng = S.Engine(2); c = eng.clips["walk"]; enc = c["enc"]
def chain(yaws, tokens=8, dx=1.1):
    sess, w0 = eng.chain_start("walk", 40, "thin"); out = []
    for y in yaws:
        wn, d = eng.chain_step(sess, "walk", 100, tokens, dx, 0.0, y); out.append(wn)
    W = np.concatenate(out); pts, h, root = S.egocentric_points(enc, W)
    return pts, h, root, S.voxelize_ego(pts, sess["y0"], "thin")
sc = {"straight": [0]*8, "left .35": [.35]*8, "S-curve": [.4,.4,.4,0,-.4,-.4,-.4,-.4], "right .35": [-.35]*8}
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
res = {}
for name, y in sc.items():
    res[name] = chain(y)
    r = res[name][2]
    ax[0].plot(r[:, 0], r[:, 2], label=name)
    ax[0].plot(r[::28, 0], r[::28, 2], "k.", ms=4)
ax[0].set_aspect("equal"); ax[0].invert_yaxis(); ax[0].set_xlabel("x (forward at start), m"); ax[0].set_ylabel("z (right of travel), m  [axis flipped: left = up]"); ax[0].legend(); ax[0].set_title("world root paths (dots = chunk boundaries)"); ax[0].grid(alpha=.3)
pts, h, root, vox = res["S-curve"]
ax[1].plot(np.degrees(np.unwrap(h)), "b"); ax[1].set_title("S-curve world heading (deg) over frames; vertical lines = chunk boundaries")
for k in range(0, len(h), 28): ax[1].axvline(k, color="gray", lw=.5)
fig.tight_layout(); fig.savefig("chain_paths.png", dpi=80); plt.close(fig)
# montage: left-turn chain, frames around 2 chunk boundaries; side (x vs y) and top (x vs z) max-projections of the egocentric voxels
pts, h, root, vox = res["left .35"]
G = vox.reshape(len(vox), S.N, S.N, S.N)  # t,z,y,x
sel = list(range(22, 36, 2)) + list(range(50, 64, 2))
fig, ax = plt.subplots(2, len(sel), figsize=(1.0*len(sel), 3.3))
for i, f in enumerate(sel):
    ax[0, i].imshow(G[f].any(axis=0)[::-1], cmap="gray_r", interpolation="nearest"); ax[0, i].set_title(f"{f}\nhd{np.degrees(h[f]):.0f}", fontsize=6)
    ax[1, i].imshow(G[f].any(axis=1), cmap="gray_r", interpolation="nearest")
    for a in ax[:, i]: a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_ylabel("side", fontsize=6); ax[1, 0].set_ylabel("top", fontsize=6)
fig.suptitle("left-turn chain, egocentric voxels; chunk boundaries at frames 28 and 56 (cols with 28/56 neighbours)", fontsize=7)
fig.tight_layout(); fig.savefig("chain_montage.png", dpi=90); plt.close(fig)
print("done")

"""Evaluate a learned latent motion model (v1 MotionNet checkpoint or v2 MotionNet2 checkpoint) on held-out whole streams and on UNSEEN clips.
The rollout is closed loop from the 4 true context frames; the command is the goal pose latent (+ for v2 the x/z offset of the goal root and time-to-go).
Metrics vs the REAL MotionBricks frames after the 4 context frames: IoU (mean, p10), MOTION KEPT = mean fraction of voxels that change between consecutive
frames, learned / real (1.0 = same amount of motion; < 1 = damped towards the mean pose), and for v2 the root path error in cm (ADE over the rollout and
final error) next to a linear-interpolation baseline and a hold-still baseline. Baselines for IoU: linear blend to the goal latent, hold still, ceiling
(decode the TRUE latents).   .torch-cpu\\Scripts\\python.exe eval_motion.py --ckpt motion2.pt [--cap 60]
Writes rollouts_<stem>_{val,unseen}.png (silhouettes: real / learned / blend) and roots_<stem>_{val,unseen}.png (top-down root paths, v2 only)."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import lm_data as D
import lm_deploy
from lm_models import MotionNet, MotionNet2, PoseAE

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--cap", type=int, default=60)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--data", default="dataset3", help="dataset3 = deployment inputs (true context, placed goal); dataset2 = goal is a frame of MotionBricks' own stream")
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
stem = Path(a.ckpt).stem

dd = lm_deploy.load(a.data)
bits, stream, streams, first, clips, R, GR, gidx = dd["bits"], dd["stream"], dd["streams"], dd["first"], dd["clips"], dd["R"], dd["GR"], dd["gidx"]
sp = D.splits(streams, clips)
ck = torch.load("pose_ae.pt")
ae = PoseAE(ck["latent"], ck["width"]); ae.load_state_dict(ck["state"]); ae.eval()
thr = ck["thr"]
cm = torch.load(a.ckpt, weights_only=False)
v2 = cm.get("kind") == "v2"
net = MotionNet2(cm["latent"], cm["hidden"]) if v2 else MotionNet(cm["latent"])
net.load_state_dict(cm["state"]); net.eval()
zmu, zsd = cm["zmu"], cm["zsd"]
Zn = ((dd["Z"] - zmu) / zsd).astype(np.float32)
Gn = ((dd["G"] - zmu) / zsd).astype(np.float32)
info = {sid: {"off": first[sid], "T": s["frames"], "g": 4 * (s["req"]["tokens"] - 1)} for sid, s in streams.items()}


def rollout(sid):
    """closed loop from the 4 true context frames. Returns normalised latents [T,L] and (v2) root positions [T,3]."""
    i = info[sid]; z = Zn[i["off"]:i["off"] + i["T"]]
    hist = torch.from_numpy(z[:4])[None]; zg = torch.from_numpy(Gn[gidx[sid]])[None]
    out = [z[k] for k in range(4)]
    if v2:
        r = R[i["off"]:i["off"] + i["T"]]; rhist = torch.from_numpy(r[:4])[None]; gxz = torch.from_numpy(GR[gidx[sid]][[0, 2]])[None]; rout = [r[k] for k in range(4)]
    with torch.no_grad():
        for t in range(3, i["T"] - 1):
            tau = torch.tensor([(i["g"] - t) / 30.0], dtype=torch.float32)
            if v2:
                dz, vel = net(hist, zg, tau, rhist, gxz - rhist[:, -1, [0, 2]])
                rn = rhist[:, -1] + vel / 30; rout.append(rn[0].numpy()); rhist = torch.cat([rhist[:, 1:], rn[:, None]], 1)
            else:
                dz = net(hist, zg, tau)
            zn = hist[:, -1] + dz
            out.append(zn[0].numpy()); hist = torch.cat([hist[:, 1:], zn[:, None]], 1)
    return np.array(out, np.float32), (np.array(rout, np.float32) if v2 else None)


def decode_np(zn):
    with torch.no_grad():
        return np.concatenate([(torch.sigmoid(ae.decode(torch.from_numpy(np.asarray(zn[i:i + 128], np.float32)) * torch.from_numpy(zsd) + torch.from_numpy(zmu))) > thr).flatten(1).numpy()
                               for i in range(0, len(zn), 128)])


def change_frac(v):
    """mean fraction of voxels that differ between consecutive frames (symmetric difference / union)."""
    v = v.astype(bool)
    return float(np.mean([(v[k] ^ v[k + 1]).sum() / max(1, (v[k] | v[k + 1]).sum()) for k in range(len(v) - 1)]))


def evaluate(name, ids):
    ids = list(ids)[: a.cap]
    iou = {k: [] for k in ["ceiling", "learned", "blend", "hold"]}
    per, chg, store = [], [], {}
    rerr = {k: [] for k in ["learned", "interp", "hold"]}; rfin = {k: [] for k in rerr}
    for sid in ids:
        i = info[sid]; T = i["T"]; z = Zn[i["off"]:i["off"] + T]
        real = D.unpack(bits, np.arange(i["off"], i["off"] + T)) > .5
        zl, rl = rollout(sid)
        zb = np.array([z[0] + (Gn[gidx[sid]] - z[0]) * min(1.0, k / i["g"]) for k in range(T)], np.float32)
        res = {"ceiling": decode_np(z), "learned": decode_np(zl), "blend": decode_np(zb), "hold": decode_np(np.repeat(z[:1], T, 0))}
        row = {}
        for k, v in res.items():
            m = D.iou(v[4:], real[4:]); iou[k].append(m); row[k] = float(m.mean())
        per.append(row)
        chg.append((change_frac(real[3:]), change_frac(res["learned"][3:])))
        if v2:
            r = R[i["off"]:i["off"] + T]
            lin = np.array([r[3] + (GR[gidx[sid]] - r[3]) * min(1.0, (k - 3) / (i["g"] - 3)) for k in range(T)], np.float32)
            hold = np.repeat(r[3:4], T, 0)
            for k, p in [("learned", rl), ("interp", lin), ("hold", hold)]:
                d = np.linalg.norm((p - r)[4:][:, [0, 2]], axis=1) * 100
                rerr[k].append(d.mean()); rfin[k].append(d[-1])
        store[sid] = (real, res, rl, R[i["off"]:i["off"] + T] if v2 else None)
    print(f"[{name}] {len(ids)} streams, {sum(len(x) for x in iou['learned'])} frames after the context")
    for k in ["ceiling", "learned", "blend", "hold"]:
        v = np.concatenate(iou[k]); print(f"    IoU {k:8s} mean {v.mean():.3f}  p10 {np.percentile(v, 10):.3f}")
    wl = np.mean([p["learned"] > p["blend"] for p in per])
    print(f"    learned beats blend in {wl:.2f} of streams; mean gain over blend {np.mean([p['learned'] - p['blend'] for p in per]):+.3f}")
    cr, cl = np.mean([c[0] for c in chg]), np.mean([c[1] for c in chg])
    print(f"    MOTION KEPT: voxels changing per frame real {cr:.3f} vs learned {cl:.3f} -> learned/real = {cl / cr:.2f}")
    if v2:
        for k in rerr:
            print(f"    root {k:8s} ADE {np.mean(rerr[k]):6.1f} cm   final error {np.mean(rfin[k]):6.1f} cm   (median final {np.median(rfin[k]):.1f})")
    return store, ids


rng = np.random.default_rng(a.seed)
val_ids = sorted(sp["val"]); unseen_ids = sorted(sp["unseen"]); rng.shuffle(unseen_ids)
print(f"checkpoint {a.ckpt} ({'v2 with root head' if v2 else 'v1 latent only'}, steps {cm.get('steps', 'n/a')})")
for name, ids in [("val", val_ids), ("unseen", unseen_ids)]:
    store, ids = evaluate("held-out whole streams" if name == "val" else "UNSEEN CLIPS", ids)
    pick = [ids[j] for j in np.linspace(0, len(ids) - 1, 4).astype(int)]
    fig, ax = plt.subplots(len(pick) * 3, 9, figsize=(13, 2.0 * len(pick) * 3))
    for r, sid in enumerate(pick):
        real, res = store[sid][0], store[sid][1]
        for c, tt in enumerate(np.linspace(0, len(real) - 1, 9).astype(int)):
            for q, (lab, m) in enumerate([("real", real[tt]), ("learned", res["learned"][tt]), ("blend", res["blend"][tt])]):
                x = ax[r * 3 + q, c]
                x.imshow(m.reshape(D.N, D.N, D.N).any(axis=0)[::-1], cmap="gray_r", interpolation="nearest"); x.set_xticks([]); x.set_yticks([])
                if c == 0:
                    x.set_ylabel(f"{lab}\n{streams[sid]['ctx'][:5]}>{streams[sid]['tgt'][:5]}", fontsize=6)
                if q == 0:
                    x.set_title(f"t={tt}", fontsize=6)
    fig.tight_layout(); fig.savefig(f"rollouts_{stem}_{name}.png", dpi=85); plt.close(fig)
    if v2:
        sel = ids[:8]
        fig, ax = plt.subplots(2, 4, figsize=(12, 6))
        for x, sid in zip(ax.ravel(), sel):
            real_r, learned_r = store[sid][3], store[sid][2]
            x.plot(real_r[:, 0], real_r[:, 2], "k-o", ms=2, label="real"); x.plot(learned_r[:, 0], learned_r[:, 2], "r-o", ms=2, label="learned")
            x.set_aspect("equal"); x.set_title(f"{streams[sid]['ctx'][:6]}>{streams[sid]['tgt'][:6]}", fontsize=7); x.invert_yaxis()
        ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"roots_{stem}_{name}.png", dpi=85); plt.close(fig)
print("figures written: rollouts_" + stem + "_{val,unseen}.png" + (", roots_" + stem + "_{val,unseen}.png" if v2 else ""))

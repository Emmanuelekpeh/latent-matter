"""Train a nonlinear LATENT MOTION MODEL on real MotionBricks streams and test whether it reproduces motion on held-out data without any per-frame target.
Command given to the model = goal pose latent (the MotionBricks target pose) + time-to-go; history = the last 4 latents (MotionBricks' own context length).
Trained with closed-loop unrolls (its own predictions are fed back), latent MSE + decoded-voxel loss through the frozen pose decoder.
Evaluated on: held-out whole streams, and streams touching clips never seen by the pose model (hard test). Baselines: linear blend to the goal, hold still,
and the ceiling (decode the TRUE latents).
    .torch-cpu\\Scripts\\python.exe train_motion.py [--minutes 20] [--H 12] [--eval-only]
Needs pose_ae.pt + pose_latents.npz (train_pose_ae.py)."""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import lm_data as D
from lm_models import MotionNet, PoseAE, voxel_loss

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=20)
ap.add_argument("--H", type=int, default=12, help="closed-loop unroll length")
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--decode-every", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--vox-weight", type=float, default=0.3)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--out", default="motion.pt", help="checkpoint to write / read; figures are tagged with its stem")
ap.add_argument("--eval-cap", type=int, default=60)
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
torch.manual_seed(1)
rng = np.random.default_rng(1)

bits, stream, t_all, streams, first, clips = D.load()
sp = D.splits(streams, clips)
ck = torch.load("pose_ae.pt")
ae = PoseAE(ck["latent"], ck["width"]); ae.load_state_dict(ck["state"]); ae.eval()
for p in ae.parameters():
    p.requires_grad_(False)
thr = ck["thr"]
L = ck["latent"]
Z = np.load("pose_latents.npz")["Z"]
tr_frames = np.where(np.isin(stream, list(sp["train"])))[0]
zmu, zsd = Z[tr_frames].mean(0), Z[tr_frames].std(0) + 1e-6
Zn = ((Z - zmu) / zsd).astype(np.float32)
zmu_t, zsd_t = torch.from_numpy(zmu), torch.from_numpy(zsd)
print(f"latent {L}, AE threshold {thr}, held-out clips {sp['holdout_clips']}", flush=True)

info = {}
for sid, s in streams.items():
    T = s["frames"]
    info[sid] = {"off": first[sid], "T": T, "g": 4 * (s["req"]["tokens"] - 1)}
train_ids = sorted(sp["train"])
net = MotionNet(L)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)


def denorm(zn):
    return zn * zsd_t + zmu_t


def window_batch(B, H):
    sids = rng.choice(train_ids, size=B)
    hist, zg, g, off, t0 = [], [], [], [], []
    for sid in sids:
        i = info[sid]
        t = int(rng.integers(3, max(4, i["T"] - H - 1)))
        hist.append(Zn[i["off"] + t - 3:i["off"] + t + 1]); zg.append(Zn[i["off"] + i["g"]]); g.append(i["g"]); off.append(i["off"]); t0.append(t)
    return (torch.from_numpy(np.stack(hist)), torch.from_numpy(np.stack(zg)), np.array(g), np.array(off), np.array(t0))


def train():
    t0 = time.time()
    deadline = t0 + a.minutes * 60
    step = 0
    run = [0.0, 0.0]
    while time.time() < deadline:
        frac = (time.time() - t0) / (a.minutes * 60)
        for gp in opt.param_groups:
            gp["lr"] = a.lr * (0.5 * (1 + np.cos(np.pi * min(1, frac))) * 0.97 + 0.03)
        hist, zg, g, off, ts = window_batch(a.batch, a.H)
        lat_loss, vox_loss, nvox = 0.0, 0.0, 0
        for k in range(a.H):
            tau = torch.from_numpy(((g - (ts + k)) / 30.0).astype(np.float32))
            z_next = hist[:, -1] + net(hist, zg, tau)
            target = torch.from_numpy(Zn[off + ts + k + 1])
            lat_loss = lat_loss + ((z_next - target) ** 2).mean()
            if (k + 1) % a.decode_every == 0:
                y = torch.from_numpy(D.unpack(bits, off + ts + k + 1)).view(-1, 1, D.N, D.N, D.N)
                vox_loss = vox_loss + voxel_loss(ae.decode(denorm(z_next)), y); nvox += 1
            hist = torch.cat([hist[:, 1:], z_next[:, None]], 1)
        loss = lat_loss / a.H + a.vox_weight * (vox_loss / max(1, nvox))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); step += 1
        run[0] += float(lat_loss.detach()) / a.H; run[1] += float(vox_loss.detach()) / max(1, nvox)
        if step % 20 == 0:
            print(f"step {step} lat {run[0] / 20:.4f} vox {run[1] / 20:.4f} {time.time() - t0:.0f}s", flush=True); run = [0.0, 0.0]
    torch.save({"state": net.state_dict(), "latent": L, "zmu": zmu, "zsd": zsd}, a.out)


def rollout(sid):
    """Closed loop from the 4 true context latents; returns normalised predicted latents [T,L]."""
    i = info[sid]
    z = Zn[i["off"]:i["off"] + i["T"]]
    zg = torch.from_numpy(z[i["g"]])[None]
    hist = torch.from_numpy(z[:4])[None]
    out = [z[k] for k in range(4)]
    with torch.no_grad():
        for t in range(3, i["T"] - 1):
            tau = torch.tensor([(i["g"] - t) / 30.0], dtype=torch.float32)
            zn = hist[:, -1] + net(hist, zg, tau)
            out.append(zn[0].numpy()); hist = torch.cat([hist[:, 1:], zn[:, None]], 1)
    return np.array(out, np.float32)


def decode_np(zn):
    with torch.no_grad():
        outs = []
        for i in range(0, len(zn), 128):
            outs.append((torch.sigmoid(ae.decode(denorm(torch.from_numpy(np.asarray(zn[i:i + 128], np.float32))))) > thr).flatten(1).numpy())
    return np.concatenate(outs)


def evaluate(name, ids, draw=None):
    ids = list(ids)[: a.eval_cap]
    net.eval()
    agg = {k: [] for k in ["ceiling", "learned", "blend", "hold"]}
    per = []
    store = {}
    for sid in ids:
        i = info[sid]; T = i["T"]
        z = Zn[i["off"]:i["off"] + T]
        real = D.unpack(bits, np.arange(i["off"], i["off"] + T)) > .5
        zl = rollout(sid)
        zb = np.array([z[0] + (z[i["g"]] - z[0]) * min(1.0, k / i["g"]) for k in range(T)], np.float32)
        zh = np.repeat(z[:1], T, 0)
        res = {"ceiling": decode_np(z), "learned": decode_np(zl), "blend": decode_np(zb), "hold": decode_np(zh)}
        row = {}
        for k, v in res.items():
            m = D.iou(v[4:], real[4:])  # frames after the 4 given context frames
            agg[k].append(m); row[k] = float(m.mean())
        per.append(row); store[sid] = (real, res)
    print(f"[{name}] {len(ids)} streams, {sum(len(x) for x in agg['learned'])} frames after the context")
    for k in ["ceiling", "learned", "blend", "hold"]:
        v = np.concatenate(agg[k])
        print(f"    {k:8s} mean IoU vs real MotionBricks {v.mean():.3f}  p10 {np.percentile(v, 10):.3f}")
    wl = np.mean([p["learned"] > p["blend"] for p in per]); wh = np.mean([p["learned"] > p["hold"] for p in per])
    print(f"    learned beats blend in {wl:.2f} of streams, beats hold in {wh:.2f}; mean gain over blend {np.mean([p['learned'] - p['blend'] for p in per]):+.3f}", flush=True)
    net.train()
    return store, ids


if not a.eval_only:
    train()
else:
    ckm = torch.load(a.out, weights_only=False); net.load_state_dict(ckm["state"])
net.eval()
val_ids = sorted(sp["val"])
unseen_ids = sorted(sp["unseen"])
rng.shuffle(unseen_ids)
store_v, ids_v = evaluate("held-out whole streams (all clips seen by the models)", val_ids)
store_u, ids_u = evaluate("UNSEEN CLIPS (pose AE and motion model never saw these clips)", unseen_ids)
for name, store, ids in [("val", store_v, ids_v), ("unseen", store_u, ids_u)]:
    pick = [ids[j] for j in np.linspace(0, len(ids) - 1, 4).astype(int)]
    fig, ax = plt.subplots(len(pick) * 3, 9, figsize=(13, 2.0 * len(pick) * 3))
    for r, sid in enumerate(pick):
        real, res = store[sid]; T = len(real)
        for c, tt in enumerate(np.linspace(0, T - 1, 9).astype(int)):
            for q, (lab, m) in enumerate([("real", real[tt]), ("learned", res["learned"][tt]), ("blend", res["blend"][tt])]):
                x = ax[r * 3 + q, c]
                x.imshow(m.reshape(D.N, D.N, D.N).any(axis=0)[::-1], cmap="gray_r", interpolation="nearest"); x.set_xticks([]); x.set_yticks([])
                if c == 0:
                    x.set_ylabel(f"{lab}\n{streams[sid]['ctx'][:5]}>{streams[sid]['tgt'][:5]}", fontsize=6)
                if q == 0:
                    x.set_title(f"t={tt}", fontsize=6)
    fig.tight_layout(); fig.savefig(f"motion2_rollouts_{name}.png" if a.out == "motion.pt" else f"rollouts_{Path(a.out).stem}_{name}.png", dpi=85); plt.close(fig)
print("wrote motion2_rollouts_val.png / motion2_rollouts_unseen.png")


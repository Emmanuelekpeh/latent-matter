"""Motion model v2: latent motion + ROOT TRAVEL. Command = goal pose latent + remaining x/z offset to the goal root + time-to-go (no per-frame guide).
Differences to train_motion.py (v1): residual LayerNorm MLP (MotionNet2), a root-velocity head (needs dataset2/roots.npz from gen_roots.py),
an extra TEACHER-FORCED one-step loss (the closed-loop MSE alone damps motion towards the mean pose = "loses large excursions"; matching the real
one-step latent delta / root velocity from true histories penalises that damping directly), and closed-loop root position loss.
    .torch-cpu\\Scripts\\python.exe train_motion2.py [--minutes 25] [--H 16] [--threads 6] [--out motion2.pt]
Needs pose_ae.pt + pose_latents.npz (train_pose_ae.py) and dataset2/roots.npz (gen_roots.py). Evaluate with eval_motion.py."""
import argparse
import time

import numpy as np
import torch

import lm_data as D
import lm_deploy
from lm_models import MotionNet2, PoseAE, voxel_loss

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=25)
ap.add_argument("--H", type=int, default=16, help="closed-loop unroll length")
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--decode-every", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--vox-weight", type=float, default=0.3)
ap.add_argument("--tf-weight", type=float, default=1.0, help="weight of the teacher-forced one-step delta loss (0 = off)")
ap.add_argument("--root-weight", type=float, default=1.0)
ap.add_argument("--hidden", type=int, default=512)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--out", default="motion2.pt")
ap.add_argument("--data", default="dataset3", help="dataset3 = deployment inputs (true context, placed goal), dataset2 = goal is a frame of the stream")
ap.add_argument("--init", default=None, help="continue from this v2 checkpoint (its normalisation is kept)")
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
torch.manual_seed(1)
rng = np.random.default_rng(1)

dd = lm_deploy.load(a.data)
bits, stream, streams, first, clips, R, GR, gidx = dd["bits"], dd["stream"], dd["streams"], dd["first"], dd["clips"], dd["R"], dd["GR"], dd["gidx"]
sp = D.splits(streams, clips)
ck = torch.load("pose_ae.pt")
ae = PoseAE(ck["latent"], ck["width"]); ae.load_state_dict(ck["state"]); ae.eval()
for p in ae.parameters():
    p.requires_grad_(False)
L = ck["latent"]
Z = dd["Z"]
init = torch.load(a.init, weights_only=False) if a.init else None
if init is not None:
    zmu, zsd = init["zmu"], init["zsd"]
else:
    tr_frames = np.where(np.isin(stream, list(sp["train"])))[0]
    zmu, zsd = Z[tr_frames].mean(0), Z[tr_frames].std(0) + 1e-6
Zn = ((Z - zmu) / zsd).astype(np.float32)
Gn = ((dd["G"] - zmu) / zsd).astype(np.float32)
zmu_t, zsd_t = torch.from_numpy(zmu), torch.from_numpy(zsd)
print(f"latent {L}, held-out clips {sp['holdout_clips']}, train streams {len(sp['train'])}", flush=True)

info = {sid: {"off": first[sid], "T": s["frames"], "g": 4 * (s["req"]["tokens"] - 1)} for sid, s in streams.items()}
train_ids = sorted(sp["train"])
net = MotionNet2(L, init["hidden"] if init else a.hidden)
if init is not None:
    net.load_state_dict(init["state"]); a.hidden = init["hidden"]
    print(f"continuing from {a.init} ({init.get('steps')} steps)", flush=True)
print(f"MotionNet2 parameters: {sum(p.numel() for p in net.parameters()):,}", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
HIST = np.arange(-3, 1)


def denorm(zn):
    return zn * zsd_t + zmu_t


def window_batch(B, H):
    sids = rng.choice(train_ids, size=B)
    off = np.array([info[s]["off"] for s in sids]); g = np.array([info[s]["g"] for s in sids])
    ts = np.array([int(rng.integers(3, max(4, info[s]["T"] - H - 1))) for s in sids])
    gi = np.array([gidx[int(s)] for s in sids])
    return off, g, ts, gi


def rg_of(gi, rcur_xz):
    return torch.from_numpy(GR[gi][:, [0, 2]]) - rcur_xz


def train():
    t0 = time.time()
    deadline = t0 + a.minutes * 60
    step, run = 0, np.zeros(5)
    while time.time() < deadline:
        frac = (time.time() - t0) / (a.minutes * 60)
        for gp in opt.param_groups:
            gp["lr"] = a.lr * (0.5 * (1 + np.cos(np.pi * min(1, frac))) * 0.97 + 0.03)
        off, g, ts, gi = window_batch(a.batch, a.H)
        base = (off + ts)[:, None] + HIST
        hist = torch.from_numpy(Zn[base]); rhist = torch.from_numpy(R[base])
        zg = torch.from_numpy(Gn[gi])
        lat = vox = tf = rpos = rvel = 0.0; nvox = 0
        for k in range(a.H):
            tau = torch.from_numpy(((g - (ts + k)) / 30.0).astype(np.float32))
            true_vel = torch.from_numpy((R[off + ts + k + 1] - R[off + ts + k]) * 30)
            zt = torch.from_numpy(Zn[off + ts + k + 1]); rt = torch.from_numpy(R[off + ts + k + 1])
            dz, v = net(hist, zg, tau, rhist, rg_of(gi, rhist[:, -1, [0, 2]]))
            z_next = hist[:, -1] + dz; r_next = rhist[:, -1] + v / 30
            lat = lat + ((z_next - zt) ** 2).mean()
            rpos = rpos + ((r_next - rt) ** 2).mean() * 25.0  # metres -> comparable scale (5 cm error ~ 0.06)
            rvel = rvel + ((v - true_vel) ** 2).mean()

            if (k + 1) % a.decode_every == 0:
                y = torch.from_numpy(D.unpack(bits, off + ts + k + 1)).view(-1, 1, D.N, D.N, D.N)
                vox = vox + voxel_loss(ae.decode(denorm(z_next)), y); nvox += 1
            hist = torch.cat([hist[:, 1:], z_next[:, None]], 1)
            rhist = torch.cat([rhist[:, 1:], r_next[:, None]], 1)
        H = a.H
        if a.tf_weight > 0:  # teacher-forced one step from the TRUE history at every unroll index, as one batched call
            ix = (off + ts)[:, None] + np.arange(H)[None, :]  # [B,H] frame index of the current frame
            bk = (ix[..., None] + HIST).reshape(-1, 4)
            hT = torch.from_numpy(Zn[bk]); rT = torch.from_numpy(R[bk])
            tauT = torch.from_numpy(((g[:, None] - (ts[:, None] + np.arange(H)[None, :])) / 30.0).astype(np.float32).reshape(-1))
            zgT = zg[:, None].expand(-1, H, -1).reshape(-1, L)
            rgT = torch.from_numpy(GR[np.repeat(gi, H)][:, [0, 2]]) - rT[:, -1, [0, 2]]
            dzT, vT = net(hT, zgT, tauT, rT, rgT)
            tf = ((dzT - torch.from_numpy(Zn[ix + 1].reshape(-1, L) - Zn[ix].reshape(-1, L))) ** 2).mean() * 4.0 \
                + ((vT - torch.from_numpy((R[ix + 1] - R[ix]).reshape(-1, 3) * 30)) ** 2).mean()
            tf = tf * H  # reported/weighted per step like the other terms
        loss = lat / H + a.vox_weight * (vox / max(1, nvox)) + a.tf_weight * tf / H + a.root_weight * (rpos + rvel) / H
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); step += 1
        run += [float(lat) / H, float(vox) / max(1, nvox), float(tf) / H, float(rpos) / H, float(rvel) / H]
        if step % 20 == 0:
            print(f"step {step} lat {run[0] / 20:.4f} vox {run[1] / 20:.4f} tf {run[2] / 20:.4f} rpos {run[3] / 20:.4f} rvel {run[4] / 20:.4f} {time.time() - t0:.0f}s", flush=True)
            run[:] = 0
        if step % 200 == 0:
            torch.save({"kind": "v2", "state": net.state_dict(), "latent": L, "hidden": a.hidden, "zmu": zmu, "zsd": zsd, "steps": step}, a.out)
    torch.save({"kind": "v2", "state": net.state_dict(), "latent": L, "hidden": a.hidden, "zmu": zmu, "zsd": zsd, "steps": step}, a.out)
    print(f"saved {a.out} after {step} steps, {time.time() - t0:.0f}s", flush=True)


train()

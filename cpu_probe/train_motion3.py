"""Motion model v3: latent motion + root travel + HEADING (turning), trained on chained MotionBricks chunks with yaw commands (gen_chain_data.py -> encode_chain.py).
Same recipe as train_motion2.py (closed-loop unroll + teacher-forced one-step loss + closed-loop root loss) with the body-frame root features / heading head of
MotionNet3 and left/right MIRROR augmentation (mirrored voxels' latents, right axis and turn direction flipped).
    .torch-cpu\\Scripts\\python.exe train_motion3.py [--minutes 40] [--H 16] [--threads 6] [--out motion3.pt] [--data chain_data] [--init motion3.pt]
Reuses the pose AE (pose_ae.pt) and the latent normalisation of motion2_dep.pt (so the deployed pose encoder/decoder ONNX files stay the same)."""
import argparse
import time

import numpy as np
import torch

import lm_chain
import lm_data as D
from lm_models import MotionNet3, PoseAE, body_feats, body_step, voxel_loss

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=40)
ap.add_argument("--H", type=int, default=16, help="closed-loop unroll length")
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--decode-every", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--vox-weight", type=float, default=0.3)
ap.add_argument("--tf-weight", type=float, default=1.0)
ap.add_argument("--root-weight", type=float, default=1.0)
ap.add_argument("--start-share", type=float, default=0.5, help="share of windows that start at the deployment start (frame 3, true context)")
ap.add_argument("--hidden", type=int, default=512)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--out", default="motion3.pt")
ap.add_argument("--data", default="chain_data")
ap.add_argument("--init", default=None, help="continue from this v3 checkpoint")
ap.add_argument("--norm", default="motion2_dep.pt", help="checkpoint whose zmu/zsd define the latent normalisation")
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
torch.manual_seed(1)
rng = np.random.default_rng(1)

d = lm_chain.load(a.data)
lat = np.load(D.HERE / a.data / "latents.npz")
if len(lat["Z"]) != len(d["bits"]):
    raise RuntimeError("latents.npz does not match the data (rerun encode_chain.py)")
ck = torch.load("pose_ae.pt")
ae = PoseAE(ck["latent"], ck["width"]); ae.load_state_dict(ck["state"]); ae.eval()
for p in ae.parameters():
    p.requires_grad_(False)
L = ck["latent"]
init = torch.load(a.init, weights_only=False) if a.init else None
nm = torch.load(a.norm, weights_only=False)
zmu, zsd = nm["zmu"], nm["zsd"]
norm = lambda z: ((z - zmu) / zsd).astype(np.float32)
Zn, Zmn, Gn, Gmn = norm(lat["Z"]), norm(lat["Zm"]), norm(lat["G"]), norm(lat["Gm"])
root, goal, T, off = d["root"], d["goal"], d["T"], d["off"]
tr_idx, va_idx = lm_chain.split(d["chain"])
print(f"{len(T)} chunks ({len(np.unique(d['chain']))} chains), {len(root)} frames; train {len(tr_idx)} / val {len(va_idx)} chunks; latent {L}", flush=True)
zmu_t, zsd_t = torch.from_numpy(zmu), torch.from_numpy(zsd)

net = MotionNet3(L, init["hidden"] if init else a.hidden)
if init is not None:
    net.load_state_dict(init["state"]); a.hidden = init["hidden"]
    print(f"continuing from {a.init} ({init.get('steps')} steps)", flush=True)
print(f"MotionNet3 parameters: {sum(p.numel() for p in net.parameters()):,}", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
HIST = np.arange(-3, 1)


def denorm(zn):
    return zn * zsd_t + zmu_t


def pick(Z, Zm, idx, s):
    """latent rows idx (any shape) of the plain (s = +1) or mirrored (s = -1) stream; s broadcastable to idx's leading axis."""
    s = s.reshape(s.shape + (1,) * (idx.ndim - s.ndim))
    return np.where((s > 0)[..., None], Z[idx], Zm[idx])


def true_out(i0, i1, s):
    """Model output that reproduces the true step i0 -> i1 (body frame at i0, mirror applied): [B,4] = fwd, up, right, heading rate (m/s, rad/s)."""
    r0, r1 = torch.from_numpy(root[i0]), torch.from_numpy(root[i1])
    h = r0[:, 3]
    f = torch.stack([torch.sin(h), torch.cos(h)], 1); r = torch.stack([-torch.cos(h), torch.sin(h)], 1)
    dxz = (r1 - r0)[:, [0, 2]]
    sg = torch.from_numpy(s).float()
    return torch.stack([(dxz * f).sum(1), r1[:, 1] - r0[:, 1], sg * (dxz * r).sum(1), sg * (r1[:, 3] - r0[:, 3])], 1) * 30


def train():
    t0 = time.time()
    deadline = t0 + a.minutes * 60
    step, run = 0, np.zeros(7)
    H = a.H
    while time.time() < deadline:
        frac = (time.time() - t0) / (a.minutes * 60)
        for gp in opt.param_groups:
            gp["lr"] = a.lr * (0.5 * (1 + np.cos(np.pi * min(1, frac))) * 0.97 + 0.03)
        c = rng.choice(tr_idx, size=a.batch)
        s = rng.choice([-1.0, 1.0], size=a.batch).astype(np.float32)
        o, Tc = off[c], T[c]
        ts = np.where(rng.random(a.batch) < a.start_share, 3, [int(rng.integers(3, max(4, t - H))) for t in Tc])
        base = (o + ts)[:, None] + HIST
        hist = torch.from_numpy(pick(Zn, Zmn, base, s))
        rh = torch.from_numpy(root[base]); rhist, hhist = rh[..., :3], rh[..., 3]
        zg = torch.from_numpy(pick(Gn, Gmn, c, s))
        gpos, gh = torch.from_numpy(goal[c, :3]), torch.from_numpy(goal[c, 3])
        sg = torch.from_numpy(s)
        g = Tc - 4  # frame index of the goal = 4*(tokens-1)
        l_lat = l_rpos = l_rh = l_rvel = l_vox = 0.0; nvox = 0
        for k in range(H):
            tau = torch.from_numpy(((g - (ts + k)) / 30.0).astype(np.float32))
            i0, i1 = o + ts + k, o + ts + k + 1
            dz, out = net(hist, zg, tau, body_feats(rhist, hhist, gpos, gh, sg))
            z_next = hist[:, -1] + dz
            p_next, h_next = body_step(rhist[:, -1], hhist[:, -1], out, sg)
            zt = torch.from_numpy(pick(Zn, Zmn, i1, s)); rt = torch.from_numpy(root[i1])
            l_lat = l_lat + ((z_next - zt) ** 2).mean()
            l_rpos = l_rpos + ((p_next - rt[:, :3]) ** 2).mean() * 25.0
            l_rh = l_rh + ((h_next - rt[:, 3]) ** 2).mean() * 25.0
            l_rvel = l_rvel + ((out - true_out(i0, i1, s)) ** 2).mean()
            if (k + 1) % a.decode_every == 0:
                y = torch.from_numpy(D.unpack(d["bits"], i1)).view(-1, 1, D.N, D.N, D.N)
                y = torch.where(sg.view(-1, 1, 1, 1, 1) > 0, y, D.mirror(y))
                l_vox = l_vox + voxel_loss(ae.decode(denorm(z_next)), y); nvox += 1
            hist = torch.cat([hist[:, 1:], z_next[:, None]], 1)
            rhist = torch.cat([rhist[:, 1:], p_next[:, None]], 1)
            hhist = torch.cat([hhist[:, 1:], h_next[:, None]], 1)
        tf = 0.0
        if a.tf_weight > 0:  # teacher-forced one step from the TRUE history at every unroll index (batched)
            ix = (o + ts)[:, None] + np.arange(H)[None, :]  # [B,H]
            bk = (ix[..., None] + HIST).reshape(-1, 4)
            sH = np.repeat(s, H)
            hT = torch.from_numpy(pick(Zn, Zmn, bk, sH))
            rT = torch.from_numpy(root[bk])
            sT = torch.from_numpy(sH)
            tauT = torch.from_numpy(((g[:, None] - (ts[:, None] + np.arange(H)[None, :])) / 30.0).astype(np.float32).reshape(-1))
            zgT = zg[:, None].expand(-1, H, -1).reshape(-1, L)
            gp_, gh_ = gpos.repeat_interleave(H, 0), gh.repeat_interleave(H)
            dzT, outT = net(hT, zgT, tauT, body_feats(rT[..., :3], rT[..., 3], gp_, gh_, sT))
            i0, i1 = ix.reshape(-1), ix.reshape(-1) + 1
            tf = ((dzT - torch.from_numpy(pick(Zn, Zmn, i1, sH) - pick(Zn, Zmn, i0, sH))) ** 2).mean() * 4.0 + ((outT - true_out(i0, i1, sH)) ** 2).mean()
            tf = tf * H
        loss = l_lat / H + a.vox_weight * (l_vox / max(1, nvox)) + a.tf_weight * tf / H + a.root_weight * (l_rpos + l_rh + l_rvel) / H
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); step += 1
        run += [float(l_lat) / H, float(l_vox) / max(1, nvox), float(tf) / H, float(l_rpos) / H, float(l_rh) / H, float(l_rvel) / H, 0]
        if step % 20 == 0:
            print(f"step {step} lat {run[0] / 20:.4f} vox {run[1] / 20:.4f} tf {run[2] / 20:.4f} rpos {run[3] / 20:.4f} rhead {run[4] / 20:.4f} rvel {run[5] / 20:.4f} {time.time() - t0:.0f}s", flush=True)
            run[:] = 0
        if step % 200 == 0:
            save(step)
    save(step)
    print(f"saved {a.out} after {step} steps, {time.time() - t0:.0f}s", flush=True)


def save(step):
    torch.save({"kind": "v3", "state": net.state_dict(), "latent": L, "hidden": a.hidden, "zmu": zmu, "zsd": zsd, "steps": (init.get("steps", 0) if init else 0) + step,
                "train_chunks": int(len(tr_idx)), "data": a.data}, a.out)


train()


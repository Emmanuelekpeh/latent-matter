"""Train a 3D-conv pose autoencoder (28^3 occupancy <-> latent) on real MotionBricks frames, CPU only.
    .torch-cpu\\Scripts\\python.exe train_pose_ae.py [--latent 64] [--minutes 25] [--width 16]
Evaluates IoU on (a) held-out whole streams, (b) frames near the TARGET pose of streams that touch held-out clips the model never saw.
Saves pose_ae.pt (model + threshold) and pose_latents.npz (z for every frame)."""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import lm_data as D

ap = argparse.ArgumentParser()
ap.add_argument("--latent", type=int, default=64)
ap.add_argument("--width", type=int, default=16)
ap.add_argument("--minutes", type=float, default=25)
ap.add_argument("--batch", type=int, default=96)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--resume", action="store_true", help="continue from pose_ae.pt (same latent/width) with a fresh lr schedule")
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
torch.manual_seed(0)
np.random.seed(0)


from lm_models import PoseAE, voxel_loss as loss_fn  # noqa: E402


bits, stream, t, streams, first, clips = D.load()
sp = D.splits(streams, clips)
print(f"frames {len(bits)} streams {len(streams)} | held-out clips {sp['holdout_clips']} | train streams {len(sp['train'])} val {len(sp['val'])} unseen-clip streams {len(sp['unseen'])}", flush=True)
tr_idx = np.where(np.isin(stream, list(sp["train"])))[0]
va_idx = np.where(np.isin(stream, list(sp["val"])))[0]
nframes = np.array([streams[int(s)]["frames"] for s in stream])
un_idx = np.where(np.isin(stream, [s for s in sp["unseen"] if streams[s]["tgt"] in sp["holdout_clips"] and streams[s]["ctx"] not in sp["holdout_clips"]]) & (t >= nframes - 8))[0]
print(f"train frames {len(tr_idx)} val frames {len(va_idx)} unseen-clip target-region frames {len(un_idx)}", flush=True)

model = PoseAE(a.latent, a.width)
if a.resume:
    ck0 = torch.load("pose_ae.pt")
    assert ck0["latent"] == a.latent and ck0["width"] == a.width, "resume needs the same --latent/--width as the checkpoint"
    model.load_state_dict(ck0["state"])
    print("resumed from pose_ae.pt", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
print("params", sum(p.numel() for p in model.parameters()), "threads", torch.get_num_threads(), flush=True)


def evaluate(idx, thr=0.5, cap=1500):
    model.eval()
    idx = idx[:: max(1, len(idx) // cap)]
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), 128):
            x = torch.from_numpy(D.unpack(bits, idx[i:i + 128])).view(-1, 1, D.N, D.N, D.N)
            p = torch.sigmoid(model(x))
            out.append(D.iou((p > thr).flatten(1).numpy(), x.flatten(1).numpy().astype(bool)))
    model.train()
    return np.concatenate(out)


t0 = time.time()
step = 0
ep = 0
deadline = t0 + a.minutes * 60
total_est = None
while time.time() < deadline:
    perm = np.random.permutation(tr_idx)
    run = 0.0
    for i in range(0, len(perm) - a.batch + 1, a.batch):
        x = torch.from_numpy(D.unpack(bits, perm[i:i + a.batch])).view(-1, 1, D.N, D.N, D.N)
        if np.random.rand() < .5:
            x = D.mirror(x)
        # cosine decay over the wall-clock budget
        frac = min(1.0, (time.time() - t0) / (a.minutes * 60))
        for g in opt.param_groups:
            g["lr"] = a.lr * (0.5 * (1 + np.cos(np.pi * frac)) * 0.97 + 0.03)
        loss = loss_fn(model(x), x)
        opt.zero_grad(); loss.backward(); opt.step()
        run += float(loss.detach()); step += 1
        if step % 25 == 0:
            print(f"ep {ep} step {step} loss {run / 25:.4f} {time.time() - t0:.0f}s", flush=True); run = 0.0
        if time.time() > deadline:
            break
    ep += 1
    v = evaluate(va_idx)
    print(f"== epoch {ep} done {time.time() - t0:.0f}s | val-stream IoU mean {v.mean():.3f} p10 {np.percentile(v, 10):.3f}", flush=True)
    torch.save({"state": model.state_dict(), "latent": a.latent, "width": a.width}, "pose_ae.pt")

# threshold chosen on validation frames only, then applied to everything
best = max([(evaluate(va_idx, th).mean(), th) for th in (.3, .4, .5, .6, .7)])
thr = best[1]
v = evaluate(va_idx, thr, cap=100000)
u = evaluate(un_idx, thr, cap=100000)
print(f"FINAL thr {thr}: held-out streams IoU mean {v.mean():.3f} p10 {np.percentile(v, 10):.3f} ({len(v)} frames) | UNSEEN CLIPS target-region IoU mean {u.mean():.3f} p10 {np.percentile(u, 10):.3f} ({len(u)} frames)", flush=True)
torch.save({"state": model.state_dict(), "latent": a.latent, "width": a.width, "thr": thr}, "pose_ae.pt")
# latents for every frame (for the motion model)
model.eval()
Z = np.empty((len(bits), a.latent), np.float32)
with torch.no_grad():
    for i in range(0, len(bits), 256):
        idx = np.arange(i, min(i + 256, len(bits)))
        Z[idx] = model.encode(torch.from_numpy(D.unpack(bits, idx)).view(-1, 1, D.N, D.N, D.N)).numpy()
np.savez("pose_latents.npz", Z=Z)
print("saved pose_ae.pt, pose_latents.npz", Z.shape, flush=True)


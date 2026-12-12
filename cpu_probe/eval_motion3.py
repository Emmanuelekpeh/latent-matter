"""Evaluate MotionNet3 (turning + chaining) on held-out chains of REAL MotionBricks /chain data (val split of lm_chain.split; never trained on).
 1. single chunk, closed loop from the 4 true context frames, true command: IoU vs the real frames (+ AE ceiling, hold-still and linear-blend baselines),
    root path error (ADE / final, cm), final heading error (deg), MOTION KEPT (voxel change per frame, learned / real).
 2. chained: the whole chain is run on the model's OWN state; each chunk's recorded command is re-applied at the model's own pose (lm_roll3.chain_command,
    exactly what the sidecar does). Reports how close the model ends to the commanded goal (position cm / heading deg) next to MotionBricks' own error for the
    same command, plus voxel count and motion kept per chunk position (does the stream decay or blow up over many chunks?).
    .torch-cpu\\Scripts\\python.exe eval_motion3.py --ckpt motion3.pt [--cap 150] [--threads 6]
Writes eval_<stem>.png (top-down paths real vs learned single-chunk, and silhouettes)."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import lm_chain
import lm_data as D
from lm_models import MotionNet3, PoseAE
from lm_roll3 import chain_command, rollout

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", default="chain_data")
ap.add_argument("--cap", type=int, default=150, help="max val chunks for the single-chunk part")
ap.add_argument("--chains", type=int, default=25, help="max val chains for the chained part")
ap.add_argument("--threads", type=int, default=0)
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
stem = Path(a.ckpt).stem

d = lm_chain.load(a.data)
lat = np.load(D.HERE / a.data / "latents.npz")
cm = torch.load(a.ckpt, weights_only=False)
if cm.get("kind") != "v3":
    raise SystemExit("not a v3 checkpoint")
ck = torch.load("pose_ae.pt")
ae = PoseAE(ck["latent"], ck["width"]); ae.load_state_dict(ck["state"]); ae.eval()
thr = ck["thr"]
net = MotionNet3(cm["latent"], cm["hidden"]); net.load_state_dict(cm["state"]); net.eval()
zmu, zsd = cm["zmu"], cm["zsd"]
norm = lambda z: ((z - zmu) / zsd).astype(np.float32)
Zn, Gn = norm(lat["Z"]), norm(lat["G"])
root, goal, T, off, chain = d["root"], d["goal"], d["T"], d["off"], d["chain"]
_, va = lm_chain.split(chain)
print(f"checkpoint {a.ckpt} (steps {cm.get('steps')}), data {a.data}: {len(T)} chunks, val {len(va)} chunks / {len(np.unique(chain[va]))} chains", flush=True)


def decode_np(zn):
    with torch.no_grad():
        return np.concatenate([(torch.sigmoid(ae.decode(torch.from_numpy(np.asarray(zn[i:i + 128], np.float32)) * torch.from_numpy(zsd) + torch.from_numpy(zmu))) > thr).flatten(1).numpy()
                               for i in range(0, len(zn), 128)])


def change_frac(v):
    v = v.astype(bool)
    return float(np.mean([(v[k] ^ v[k + 1]).sum() / max(1, (v[k] | v[k + 1]).sum()) for k in range(len(v) - 1)])) if len(v) > 1 else float("nan")


def run_chunk(c, pos3=None, hh3=None, hist=None, gpos=None, gh=None):
    """roll chunk c from its true context (default) or from a given own state; returns normalised latents, root xyz, heading for the T-4 emitted frames."""
    o, t = off[c], T[c]
    if hist is None:
        hist = torch.from_numpy(Zn[o:o + 4])[None]; rh = torch.from_numpy(root[o:o + 4])[None]; rhist, hhist = rh[..., :3], rh[..., 3]
        gpos, gh = torch.from_numpy(goal[c, :3])[None], torch.tensor([goal[c, 3]])
    else:
        rhist, hhist = pos3, hh3
        gpos, gh = torch.from_numpy(gpos)[None], torch.tensor([gh], dtype=torch.float32)
    zg = torch.from_numpy(Gn[c])[None]
    z, p, h = rollout(net, hist, rhist, hhist, zg, gpos, gh, torch.ones(1), t - 4, t - 4)
    return z[0].numpy(), p[0].numpy(), h[0].numpy()


# ---- 1. single chunk
ids = va[np.linspace(0, len(va) - 1, min(a.cap, len(va))).astype(int)]
iou = {k: [] for k in ["ceiling", "learned", "blend", "hold"]}
ade = {k: [] for k in ["learned", "interp", "hold"]}; fin = {k: [] for k in ade}; hfin = {"learned": [], "interp": [], "hold": []}
chg, store = [], {}
for c in ids:
    o, t = off[c], T[c]
    real = D.unpack(d["bits"], np.arange(o, o + t)) > .5
    z = Zn[o:o + t]
    zl, pl, hl = run_chunk(c)
    zl_full = np.concatenate([z[:4], zl])
    zb = np.array([z[3] + (Gn[c] - z[3]) * min(1.0, (k - 3) / (t - 4 - 3)) for k in range(t)], np.float32)
    res = {"ceiling": decode_np(z), "learned": decode_np(zl_full), "blend": decode_np(zb), "hold": decode_np(np.repeat(z[3:4], t, 0))}
    for k, v in res.items():
        iou[k].append(D.iou(v[4:], real[4:]))
    chg.append((change_frac(real[3:]), change_frac(res["learned"][3:])))
    r = root[o:o + t]
    gp, gh = goal[c, :3], goal[c, 3]
    lin = np.array([r[3, :3] + (gp - r[3, :3]) * min(1.0, (k - 3) / (t - 4 - 3)) for k in range(t)], np.float32)
    linh = np.array([r[3, 3] + (gh - r[3, 3]) * min(1.0, (k - 3) / (t - 4 - 3)) for k in range(t)], np.float32)
    for k, (p, h) in {"learned": (np.concatenate([r[:4, :3], pl]), np.concatenate([r[:4, 3], hl])), "interp": (lin, linh), "hold": (np.repeat(r[3:4, :3], t, 0), np.repeat(r[3:4, 3], t))}.items():
        dd = np.linalg.norm((p - r[:, :3])[4:][:, [0, 2]], axis=1) * 100
        ade[k].append(dd.mean()); fin[k].append(dd[-1]); hfin[k].append(abs(h[-1] - r[-1, 3]))
    store[c] = (real, res, pl, r)
print(f"\n[single chunks, closed loop from true context] {len(ids)} val chunks, {sum(len(x) for x in iou['learned'])} frames")
for k in iou:
    v = np.concatenate(iou[k]); print(f"    IoU {k:8s} mean {v.mean():.3f}  p10 {np.percentile(v, 10):.3f}")
cr, cl = np.nanmean([c[0] for c in chg]), np.nanmean([c[1] for c in chg])
print(f"    MOTION KEPT: real {cr:.3f} vs learned {cl:.3f} -> learned/real = {cl / cr:.2f}")
for k in ade:
    print(f"    root {k:8s} ADE {np.mean(ade[k]):6.1f} cm  final {np.mean(fin[k]):6.1f} cm (median {np.median(fin[k]):.1f})  final heading {np.degrees(np.mean(hfin[k])):6.1f} deg")

# ---- 2. chained on the model's own state
vchains = np.unique(chain[va])[:a.chains]
pos_err, head_err, mb_pos_err, mb_head_err, count_ratio, chg_ratio = {}, {}, {}, {}, {}, {}
ok_cont = []
for ch in vchains:
    cs = [c for c in va if chain[c] == ch]
    c0 = cs[0]
    hist = torch.from_numpy(Zn[off[c0]:off[c0] + 4])[None]; rh = torch.from_numpy(root[off[c0]:off[c0] + 4])[None]; rhist, hhist = rh[..., :3], rh[..., 3]
    for j, c in enumerate(cs):
        o, t = off[c], T[c]
        true3, true_h3 = root[o + 3, :3], root[o + 3, 3]
        if j > 0:
            prev = cs[j - 1]; ok_cont.append(float(np.linalg.norm(root[off[prev] + T[prev] - 1, [0, 2]] - root[o + 3, [0, 2]])))
            gpos, gh = chain_command(rhist[0, -1].numpy(), float(hhist[0, -1]), true3, true_h3, goal[c, :3], goal[c, 3])
        else:
            gpos, gh = goal[c, :3], goal[c, 3]
        z, p, h = run_chunk(c, rhist, hhist, hist, gpos, gh)
        e = float(np.linalg.norm((p[-1] - gpos)[[0, 2]]) * 100); eh = float(abs(h[-1] - gh))
        pos_err.setdefault(j, []).append(e); head_err.setdefault(j, []).append(eh)
        mb_pos_err.setdefault(j, []).append(float(np.linalg.norm((root[o + t - 1, :3] - goal[c, :3])[[0, 2]]) * 100)); mb_head_err.setdefault(j, []).append(float(abs(root[o + t - 1, 3] - goal[c, 3])))
        real = D.unpack(d["bits"], np.arange(o + 4, o + t)) > .5
        dec = decode_np(z)
        count_ratio.setdefault(j, []).append(float(dec.sum(1).mean() / max(1, real.sum(1).mean()))); chg_ratio.setdefault(j, []).append(change_frac(dec) / max(1e-6, change_frac(real)))
        hist = torch.from_numpy(z[-4:])[None]
        rhist = torch.from_numpy(p[-4:])[None]; hhist = torch.from_numpy(h[-4:].astype(np.float32))[None]
print(f"\n[chained on own state: {len(vchains)} val chains; command re-applied at the model's own pose]")
print(f"    context continuity of the recorded chain (frame 3 of chunk j+1 vs last frame of chunk j): median {np.median(ok_cont) * 100:.1f} cm")
print("    chunk#  n   pos err to commanded goal: learned / MotionBricks (cm)   heading err: learned / MB (deg)   voxel count ratio   motion kept ratio")
for j in sorted(pos_err):
    print(f"    {j:5d} {len(pos_err[j]):3d}   {np.mean(pos_err[j]):7.1f} / {np.mean(mb_pos_err[j]):6.1f}      {np.degrees(np.mean(head_err[j])):6.1f} / {np.degrees(np.mean(mb_head_err[j])):5.1f}      {np.mean(count_ratio[j]):.2f}      {np.mean(chg_ratio[j]):.2f}")

# ---- figure
sel = ids[np.linspace(0, len(ids) - 1, 8).astype(int)]
fig, ax = plt.subplots(3, 8, figsize=(18, 7))
for j, c in enumerate(sel):
    real, res, pl, r = store[c]
    x = ax[0, j]; x.plot(r[:, 0], r[:, 2], "k-o", ms=2, label="real"); x.plot(np.r_[r[:4, 0], pl[:, 0]], np.r_[r[:4, 2], pl[:, 2]], "r-o", ms=2, label="learned")
    x.plot(goal[c, 0], goal[c, 2], "g*"); x.set_aspect("equal"); x.invert_yaxis(); x.set_title(f"{d['meta'][c].get('kind', '')} chain {chain[c]}", fontsize=7)
    tt = len(real) - 1
    for q, (lab, m) in enumerate([("real", real[tt]), ("learned", res["learned"][tt])]):
        y = ax[1 + q, j]; y.imshow(m.reshape(D.N, D.N, D.N).any(axis=0)[::-1], cmap="gray_r", interpolation="nearest"); y.set_xticks([]); y.set_yticks([])
        if j == 0:
            y.set_ylabel(lab + " (last frame)")
ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"eval_{stem}.png", dpi=85); plt.close(fig)
print(f"figure written: eval_{stem}.png")

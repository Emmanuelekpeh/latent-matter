"""Export learned-model streams for the clay: for held-out streams, the motion model's closed-loop rollout (given only the 4 context latents, the goal latent and time-to-go)
decoded to voxels by the pose AE, next to the REAL MotionBricks frames of the same stream.  Writes learned_out/{name}_learned.u8 / _real.u8 (frames x 21952 bytes) + learned_out/index.json.
    .torch-cpu\\Scripts\\python.exe export_learned.py"""
import json
from pathlib import Path

import numpy as np
import torch

import lm_data as D
from lm_models import MotionNet, PoseAE

OUT = Path(__file__).resolve().parent / "learned_out"
OUT.mkdir(exist_ok=True)
bits, stream, t_all, streams, first, clips = D.load()
sp = D.splits(streams, clips)
ck = torch.load("pose_ae.pt")
ae = PoseAE(ck["latent"], ck["width"]); ae.load_state_dict(ck["state"]); ae.eval()
cm = torch.load("motion.pt", weights_only=False)  # our own checkpoint (holds numpy stats)
net = MotionNet(cm["latent"]); net.load_state_dict(cm["state"]); net.eval()
zmu, zsd = cm["zmu"], cm["zsd"]
Z = np.load("pose_latents.npz")["Z"]
Zn = ((Z - zmu) / zsd).astype(np.float32)


def learned_stream(sid):
    s = streams[sid]; off = first[sid]; T = s["frames"]; g = 4 * (s["req"]["tokens"] - 1)
    z = Zn[off:off + T]
    zg = torch.from_numpy(z[g])[None]
    hist = torch.from_numpy(z[:4])[None]
    out = [z[k] for k in range(4)]
    with torch.no_grad():
        for t in range(3, T - 1):
            zn = hist[:, -1] + net(hist, zg, torch.tensor([(g - t) / 30.0], dtype=torch.float32))
            out.append(zn[0].numpy()); hist = torch.cat([hist[:, 1:], zn[:, None]], 1)
        zs = torch.from_numpy(np.array(out, np.float32)) * torch.from_numpy(zsd) + torch.from_numpy(zmu)
        vox = np.concatenate([(torch.sigmoid(ae.decode(zs[i:i + 64])) > ck["thr"]).flatten(1).numpy() for i in range(0, len(zs), 64)])
    real = D.unpack(bits, np.arange(off, off + T)) > .5
    return vox.astype(np.uint8), real.astype(np.uint8)


rng = np.random.default_rng(21)
val = sorted(sp["val"]); un = sorted(sp["unseen"])
picks = [("val", int(x)) for x in rng.choice(val, 3, replace=False)] + [("unseen", int(x)) for x in rng.choice(un, 3, replace=False)]
index = []
for kind, sid in picks:
    lv, rv = learned_stream(sid)
    name = f"{kind}_{sid}"
    lv.tofile(OUT / f"{name}_learned.u8"); rv.tofile(OUT / f"{name}_real.u8")
    s = streams[sid]
    index.append({"name": name, "kind": kind, "sid": sid, "frames": int(len(lv)), "ctx": s["ctx"], "tgt": s["tgt"]})
    print(name, len(lv), "frames", s["ctx"][:20], ">", s["tgt"][:20], "IoU learned vs real (after context):", round(float(D.iou(lv[4:], rv[4:]).mean()), 3))
(OUT / "index.json").write_text(json.dumps(index, indent=1))


"""Export the learned models to ONNX for the sidecar (the sidecar venv has onnxruntime but no torch): pose encoder, pose decoder, motion step (v2).
    .torch-cpu\\Scripts\\python.exe export_onnx.py [--motion motion2.pt] [--out "C:\\Users\\emman\\Downloads\\latent matter\\sidecar\\learned"]
Writes pose_encoder.onnx (occupancy [B,1,28,28,28] -> latent [B,L], RAW latent), pose_decoder.onnx (raw latent -> logits [B,1,28,28,28]),
motion_step.onnx (hist [B,4,L] normalised, zg [B,L] normalised, tau [B], rhist [B,4,3], rg [B,2] -> dz [B,L] normalised, vel [B,3] m/s) and meta.json
(latent size, normalisation mean/std, decoder threshold, source checkpoints). Every graph is checked against torch (max abs difference) before it is accepted."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import lm_data as D
from lm_models import MotionNet2, PoseAE

ap = argparse.ArgumentParser()
ap.add_argument("--motion", default="motion2.pt")
ap.add_argument("--out", default=r"C:\Users\emman\Downloads\latent matter\sidecar\learned")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

ck = torch.load("pose_ae.pt")
ae = PoseAE(ck["latent"], ck["width"]); ae.load_state_dict(ck["state"]); ae.eval()
cm = torch.load(a.motion, weights_only=False)
if cm.get("kind") != "v2":
    raise SystemExit(a.motion + " is not a v2 (root head) checkpoint")
net = MotionNet2(cm["latent"], cm["hidden"]); net.load_state_dict(cm["state"]); net.eval()
L = ck["latent"]


class Enc(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m.encode(x)


class Dec(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, z):
        return self.m.decode(z)


def export(model, args, names, onames, path, dyn):
    torch.onnx.export(model, args, str(path), input_names=names, output_names=onames, opset_version=17, dynamic_axes=dyn, dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(*args)
    ref = [r.numpy() for r in (ref if isinstance(ref, tuple) else (ref,))]
    got = sess.run(None, {n: x.numpy() for n, x in zip(names, args)})
    err = max(float(np.abs(g - r).max()) for g, r in zip(got, ref))
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, max |onnx - torch| = {err:.2e}", flush=True)
    if err > 1e-3:
        raise SystemExit(f"{path.name}: ONNX output differs from torch by {err}")
    return sess


bits, stream, t_all, streams, first, clips = D.load()
x = torch.from_numpy(D.unpack(bits, np.arange(0, 64, 4))).view(-1, 1, D.N, D.N, D.N)
export(Enc(ae), (x,), ["occ"], ["z"], out / "pose_encoder.onnx", {"occ": {0: "B"}, "z": {0: "B"}})
z = torch.randn(5, L)
export(Dec(ae), (z,), ["z"], ["logits"], out / "pose_decoder.onnx", {"z": {0: "B"}, "logits": {0: "B"}})
B = 3
args = (torch.randn(B, 4, L), torch.randn(B, L), torch.rand(B), torch.randn(B, 4, 3), torch.randn(B, 2))
# a zero-initialised head would make the check trivial, so only export trained weights
export(net, args, ["hist", "zg", "tau", "rhist", "rg"], ["dz", "vel"], out / "motion_step.onnx",
       {k: {0: "B"} for k in ["hist", "zg", "tau", "rhist", "rg", "dz", "vel"]})
(out / "meta.json").write_text(json.dumps({"latent": L, "thr": float(ck["thr"]), "zmu": cm["zmu"].tolist(), "zsd": cm["zsd"].tolist(), "grid": D.N,
                                           "motion_steps_trained": cm.get("steps"), "motion_ckpt": a.motion, "root_unit": "m/s, r_next = r + v/30",
                                           "frame": "treadmill voxels (centred on each frame's own root, one fixed vertical offset per stream), thin body"}, indent=1))
print("wrote", out)

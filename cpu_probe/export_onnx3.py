"""Export MotionNet3 (turning + chaining) next to the already exported pose encoder/decoder of the sidecar: motion_step3.onnx + meta3.json.
    .torch-cpu\\Scripts\\python.exe export_onnx3.py [--motion motion3.pt] [--out "C:\\Users\\emman\\Downloads\\latent matter\\sidecar\\learned"]
motion_step3.onnx: hist [B,4,L] normalised, zg [B,L] normalised, tau [B], rfeat [B,17] -> dz [B,L] normalised, out [B,4] (fwd, up, right m/s, heading rate rad/s).
Checks before accepting: the ONNX graph vs torch, and the sidecar's numpy body_features / body_integrate vs lm_models.body_feats / body_step. The latent normalisation of the
checkpoint must equal the one in the exported meta.json (otherwise the exported pose encoder/decoder would not match the motion model)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from lm_models import MotionNet3, body_feats, body_step

ap = argparse.ArgumentParser()
ap.add_argument("--motion", default="motion3.pt")
ap.add_argument("--out", default=r"C:\Users\emman\Downloads\latent matter\sidecar\learned")
a = ap.parse_args()
out = Path(a.out)
sys.path.insert(0, str(Path(r"C:\Users\emman\Downloads\latent matter\sidecar")))
import learned as sc  # noqa: E402  (the sidecar's own numpy code is what gets verified)

cm = torch.load(a.motion, weights_only=False)
if cm.get("kind") != "v3":
    raise SystemExit(a.motion + " is not a v3 checkpoint")
meta = json.loads((out / "meta.json").read_text())
if not (np.allclose(meta["zmu"], cm["zmu"]) and np.allclose(meta["zsd"], cm["zsd"]) and meta["latent"] == cm["latent"]):
    raise SystemExit("latent normalisation differs from the exported pose encoder/decoder (meta.json): re-export the pose models too")
net = MotionNet3(cm["latent"], cm["hidden"]); net.load_state_dict(cm["state"]); net.eval()
L, B = cm["latent"], 4
args = (torch.randn(B, 4, L), torch.randn(B, L), torch.rand(B), torch.randn(B, MotionNet3.ROOT_F))
path = out / "motion_step3.onnx"
torch.onnx.export(net, args, str(path), input_names=["hist", "zg", "tau", "rfeat"], output_names=["dz", "out"], opset_version=17,
                  dynamic_axes={k: {0: "B"} for k in ["hist", "zg", "tau", "rfeat", "dz", "out"]}, dynamo=False)
sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
with torch.no_grad():
    ref = [r.numpy() for r in net(*args)]
got = sess.run(None, {n: x.numpy() for n, x in zip(["hist", "zg", "tau", "rfeat"], args)})
err = max(float(np.abs(g - r).max()) for g, r in zip(got, ref))
print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, max |onnx - torch| = {err:.2e}", flush=True)
if err > 1e-3:
    path.unlink()
    raise SystemExit(f"ONNX output differs from torch by {err}")

rng = np.random.default_rng(3)
worst_f = worst_p = worst_h = 0.0
for _ in range(50):
    rh = np.cumsum(rng.normal(0, 0.03, (4, 3)), 0) + rng.normal(0, 2, 3); hh = np.cumsum(rng.normal(0, 0.05, 4)) + rng.uniform(-9, 9)
    rg = rh[-1] + rng.normal(0, 1.5, 3); hg = float(hh[-1] + rng.uniform(-6, 6))
    f_t = body_feats(torch.from_numpy(rh)[None].float(), torch.from_numpy(hh)[None].float(), torch.from_numpy(rg)[None].float(), torch.tensor([hg]).float(), torch.ones(1))[0].numpy()
    worst_f = max(worst_f, float(np.abs(sc.body_features(rh.astype(np.float32), hh.astype(np.float32), rg.astype(np.float32), hg) - f_t).max()))
    o = rng.normal(0, 1, 4).astype(np.float32)
    p_t, h_t = body_step(torch.from_numpy(rh[-1:]).float(), torch.from_numpy(hh[-1:]).float(), torch.from_numpy(o)[None], torch.ones(1))
    p_n, h_n = sc.body_integrate(rh[-1].astype(np.float32), float(np.float32(hh[-1])), o)
    worst_p = max(worst_p, float(np.abs(p_n - p_t[0].numpy()).max())); worst_h = max(worst_h, abs(h_n - float(h_t[0])))
print(f"numpy vs torch: body features {worst_f:.2e}, integrated position {worst_p:.2e}, heading {worst_h:.2e}")
if max(worst_f, worst_p, worst_h) > 1e-3:
    path.unlink()
    raise SystemExit("numpy twins differ from the torch code")
(out / "meta3.json").write_text(json.dumps({"latent": L, "zmu": cm["zmu"].tolist(), "zsd": cm["zsd"].tolist(), "root_features": MotionNet3.ROOT_F, "motion_ckpt": a.motion,
                                            "motion_steps_trained": cm.get("steps"), "train_chunks": cm.get("train_chunks"), "data": cm.get("data"),
                                            "outputs": "fwd, up, right (m/s, body frame), heading rate (rad/s, > 0 = left); next = pos + out/30"}, indent=1))
print("wrote", path, "and meta3.json")

import sys, numpy as np
sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S
from probe_cpu import JOINTS
eng = S.Engine(2)
c = eng.clips["walk"]; enc = c["enc"]
ctx = c["world"][40:44]
tgt = eng.place_target(enc, ctx[3], "walk", 100, 1.2, 0.0)[None]
inputs, (ap, aq) = enc.encode(ctx, tgt, [8])
for k, v in inputs.items(): print(k, v.shape)
outs = eng.sess.run(None, inputs)
print([o.shape for o in outs], [o.name for o in eng.sess.get_outputs()])
o = outs[0][0]
print("out width", o.shape)
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print("global root in:", inputs["global_root_values"][0][:5])
print("out[:6,0:5]:", o[:6, 0:5])
lp = inputs["local_poses"][0]  # (8, 267)
print("in local_poses width", lp.shape)
for lo, hi, name in [(5, 92, "centered 87"), (92, 272, "rot6 180?")]:
    if hi <= o.shape[1]:
        a = o[:4, lo:hi]; b = lp[:4, (0 if lo == 5 else 87):(87 if lo == 5 else 267)]
        print(name, "ctx reproduction mean abs err", np.abs(a[:, :b.shape[1]] - b).mean() if a.shape[1] == b.shape[1] else (a.shape, b.shape))
print("local_root in", inputs["local_root_values"][0][:4])
print("out cols 272:", o[:4, 272:] if o.shape[1] > 272 else None)

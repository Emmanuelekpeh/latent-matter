import sys, numpy as np
sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S
from probe_cpu import JOINTS, qrot, qinv, qmul, heading
np.set_printoptions(precision=3, suppress=True, linewidth=180)
eng = S.Engine(2)
c = eng.clips["walk"]; enc = c["enc"]
# 1. rot6 round trip on random rotations (including w~0)
rng = np.random.default_rng(0)
q = rng.normal(size=(5000, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
q[:50] = [[1,0,0,0]]*50; q[50:100] = [[0,1,0,0]]*50; q[100:150] = [[0,0,1,0]]*50
xa = qrot(q.astype(np.float32), np.array([1.,0,0],np.float32)); ya = qrot(q.astype(np.float32), np.array([0.,1,0],np.float32))
q2 = S.rot6_to_quat(np.concatenate([xa, ya], -1))
dot = np.abs((q * q2).sum(1))
print("rot6->quat max angle err (deg):", np.degrees(2*np.arccos(np.clip(dot, -1, 1))).max())
# 2. reconstruct real FK poses from the encoder's own features
W = c["world"]; s = 40
ctx, tgt = W[s:s+4], W[s+4:s+8]
inputs, (ap, aq) = enc.encode(ctx, tgt, [8])
g = inputs["global_root_values"][0]; lp = inputs["local_poses"][0]
out = np.zeros((8, 366), np.float32)
out[:, 0:3] = g[:, :3]; out[:, 5:92] = lp[:, :87]; out[:, 92:272] = lp[:, 87:267]
w = eng.to_world(enc, out, ap, aq)
real = W[s:s+8]
print("pos err max (m):", np.abs(w[:, enc.m2p, :3] - real[:, enc.m2p, :3]).max())
dq = np.abs((w[:, enc.m2p, 3:] * real[:, enc.m2p, 3:]).sum(-1))
print("rot err max (deg):", np.degrees(2*np.arccos(np.clip(dq, -1, 1))).max())
# 3. chain straight, 8 chunks
for fid_clip, label, yaw, dz in [("walk", "straight", 0.0, 0.0), ("walk", "left turn .35/chunk", 0.35, 0.0), ("walk", "right turn -.35/chunk", -0.35, 0.0)]:
    sess, w0 = eng.chain_start("walk", 40, "thin")
    root0 = w0[3, enc.m2p[0], :3]
    print(f"--- {label}: start root", root0)
    hs = []
    for k in range(6):
        wn, d = eng.chain_step(sess, "walk", 100, 8, 1.1, dz, yaw)
        pts, h, root = S.egocentric_points(enc, wn)
        hs.append(h[-1])
        print(f"chunk {k}: gen {d['gen_ms']:.0f} ms ctx_err {d['ctx_err_cm']:.1f} cm | root end x,z = {root[-1,0]:.2f},{root[-1,2]:.2f} heading {np.degrees(h[-1]):.0f} deg | hips y {root[:,1].min():.2f}-{root[:,1].max():.2f}")
    print("heading change per chunk (deg):", np.degrees(np.diff([np.pi/2] + hs)))
# 4. egocentric: leg heading after derotation = pi/2
pts, h, root = S.egocentric_points(enc, wn)
h2 = heading(pts[:, JOINTS.index("RightLeg")], pts[:, JOINTS.index("LeftLeg")])
print("ego heading dev (rad) max:", np.abs(h2 - np.pi/2).max())
vox = S.voxelize_ego(pts, sess["y0"], "thin")
print("ego voxels", vox.shape, "volumes", vox.sum(1)[:6])

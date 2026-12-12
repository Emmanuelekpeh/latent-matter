"""CPU feasibility probe for MotionBricks SOMA (ONNX Runtime, no TensorRT / CUDA).

Re-implements the engine's encode step (motionbricks/model/soma/kernels.py) in NumPy, runs the real ONNX model on
CPU and checks (a) latency and (b) accuracy against the ground-truth motion of real mocap clips:
context = 4 poses of a clip, target = the clip's pose D frames later; the model has to generate the motion between.
The token count is forced so that the target pose sits at a known clip frame.

Usage: .cpu-venv\\Scripts\\python.exe cpu_probe\\probe_cpu.py [--threads 6,12] [--runs 20]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
wp.config.quiet = True
wp.set_device("cpu")
from motionbricks.io.bvh import load_bvh  # noqa: E402

MANIFEST = json.loads((ROOT / "motionbricks/assets/onnx/soma/soma_n1.json").read_text())
JOINTS = MANIFEST["joint_names"]
ONNX = ROOT / "motionbricks/assets/onnx/soma/mmm_v6_soma_fp32.onnx"
CLIPS = {
    "walk": "assets/motions/soma/locomotion/bs_1d_linear/Neutral_walk_forward_002__A057.bvh",
    "jump_over_obstacle": "assets/motions/soma/jump/jump_over_obstacle_0_5m_R_001__A415.bvh",
    "sit_on_chair": "assets/motions/soma/sitting/sit_on_chair_loop.bvh",
    "idle": "assets/motions/soma/locomotion/idle/idle_loop_001__A268.bvh",
}


# ---- quaternion helpers (xyzw, Hamilton) ----
def qmul(a, b):
    av, aw, bv, bw = a[..., :3], a[..., 3:4], b[..., :3], b[..., 3:4]
    return np.concatenate([aw * bv + bw * av + np.cross(av, bv), aw * bw - np.sum(av * bv, -1, keepdims=True)], -1)


def qinv(q):
    return np.concatenate([-q[..., :3], q[..., 3:4]], -1)


def qrot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def fk(local, parents):
    """local: (T, J, 7) [p, q] -> world (T, J, 7)."""
    world = np.empty_like(local)
    for j, p in enumerate(parents):
        if p < 0:
            world[:, j] = local[:, j]
        else:
            world[:, j, :3] = world[:, p, :3] + qrot(world[:, p, 3:], local[:, j, :3])
            world[:, j, 3:] = qmul(world[:, p, 3:], local[:, j, 3:])
    return world


def heading(right, left):
    across = np.stack([right[..., 0] - left[..., 0], np.zeros_like(right[..., 0]), right[..., 2] - left[..., 2]], -1)
    n = np.linalg.norm(across, axis=-1, keepdims=True)
    across = np.where(n > 1e-6, across / np.maximum(n, 1e-12), 0.0)
    fwd_x, fwd_z = across[..., 2], -across[..., 0]  # cross((0,1,0), across)
    return np.where(n[..., 0] > 1e-6, np.arctan2(fwd_x, fwd_z), 0.0)


class Encoder:
    """Mirror of encode_motionbricks_inputs_kernel + write_motionbricks_conditions_kernel (batch of one)."""

    def __init__(self, skeleton):
        self.parents = [skeleton.joint_parent(i) for i in range(skeleton.num_joints)]
        self.m2p = [skeleton.joint_index(n) for n in JOINTS]
        assert -1 not in self.m2p
        self.rl, self.ll = skeleton.joint_index("RightLeg"), skeleton.joint_index("LeftLeg")

    def alignment(self, world_ctx_last):
        hips = world_ctx_last[0, 0:3] if False else world_ctx_last[self.m2p[0], :3]
        cur = heading(world_ctx_last[self.rl, :3], world_ctx_last[self.ll, :3])
        theta = cur - np.arctan2(1.0, 0.0)  # heading_alignment (1, 0)
        q = np.array([0.0, np.sin(theta / 2), 0.0, np.cos(theta / 2)], np.float32)
        return np.array([hips[0], 0.0, hips[2]], np.float32), q

    def encode(self, ctx_world, tgt_world, tokens_allowed):
        """ctx_world: (4,J,7); tgt_world: (nt,J,7) 1..4 poses (padded with the last). Returns ONNX inputs + alignment."""
        nt = len(tgt_world)
        tgt = np.concatenate([tgt_world, np.repeat(tgt_world[-1:], 4 - nt, 0)], 0)
        world = np.concatenate([ctx_world, tgt], 0)  # (8,J,7)
        ap, aq = self.alignment(ctx_world[3])
        aqi = qinv(aq)

        def aligned(pos):
            return qrot(aqi, pos - ap)

        sel = world[:, self.m2p]  # (8, 30, 7)
        pos = aligned(sel[..., :3])  # (8,30,3)
        rot = qmul(aqi, sel[..., 3:])
        rl, ll = pos[:, JOINTS.index("RightLeg")], pos[:, JOINTS.index("LeftLeg")]
        h = heading(rl, ll)
        nxt = np.array([0, 1, 2, 3, 4, 5, 6, 7])
        nxt[:3] = [1, 2, 3]
        nxt[3] = 3
        nxt[4:] = [5, 6, 7, 7]
        hn = h[nxt]
        hd = np.arctan2(np.sin(hn - h), np.cos(hn - h))
        hips, hips_n = pos[:, 0], pos[nxt, 0]
        g = np.stack([hips[:, 0], hips[:, 1], hips[:, 2], np.cos(h), np.sin(h)], -1)
        l = np.stack([hd * 30.0, (hips_n[:, 0] - hips[:, 0]) * 30.0, (hips_n[:, 2] - hips[:, 2]) * 30.0, hips[:, 1]], -1)
        root_ground = np.stack([hips[:, 0], np.zeros(8), hips[:, 2]], -1)
        centered = (pos[:, 1:] - root_ground[:, None]).reshape(8, -1)
        xa = qrot(rot, np.array([1.0, 0, 0]))
        ya = qrot(rot, np.array([0.0, 1, 0]))
        rot6 = np.concatenate([xa, ya], -1).reshape(8, -1)
        feats = np.concatenate([centered, rot6], -1).astype(np.float32)
        idx = np.arange(8)
        mask = (idx < 4 + nt).astype(np.int32)
        lmask = mask.copy()
        lmask[3] = 0
        lmask[4 + nt - 1] = 0
        bits = 0
        for c in tokens_allowed:
            bits |= 1 << (c - 6)
        allowed = np.array([(bits >> i) & 1 for i in range(11)], np.int32)
        inputs = {
            "global_root_values": g[None].astype(np.float32),
            "has_global_root_values": mask[None],
            "local_root_values": l[None].astype(np.float32),
            "has_local_root_values": lmask[None],
            "local_poses": feats[None],
            "has_local_poses": mask[None],
            "allowed_pred_num_tokens": allowed[None],
        }
        return inputs, (ap, aq)


def make_session(threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(ONNX), so, providers=["CPUExecutionProvider"])
    return sess, time.perf_counter() - t0


def aligned_gt(world_all, enc, ap, aq):
    sel = world_all[:, enc.m2p]
    pos = qrot(qinv(aq), sel[..., :3] - ap)
    return pos


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--threads", default="6,12")
    ap_.add_argument("--runs", type=int, default=20)
    ap_.add_argument("--tokens", type=int, default=10)
    ap_.add_argument("--starts", type=int, default=6)
    args = ap_.parse_args()
    n = args.tokens
    D = 4 * (n - 1)  # target pose sits 4(n-1) frames after the first context frame (first token holds the context)
    results = {"onnx": ONNX.name, "tokens": n, "target_offset_frames": D, "latency": {}, "accuracy": {}}

    clips = {}
    for name, rel in CLIPS.items():
        c = load_bvh(ROOT / rel)
        loc = c.poses.numpy()[:: int(round(c.sample_rate / 30))]  # 30 Hz
        clips[name] = (c.skeleton, loc)
        print(f"clip {name}: {loc.shape[0]} frames @30Hz")
    enc = Encoder(clips["walk"][0])  # all clips share the SOMA hierarchy by name; indices are per skeleton

    # ---- accuracy on real clips (single session, 6 threads) ----
    sess, load_s = make_session(6)
    results["session_load_s"] = round(load_s, 2)
    print(f"session load {load_s:.1f} s; inputs {[i.name for i in sess.get_inputs()]}")
    hyp_errs = {"H1_abs_aligned": [], "H2_root_ground_rel": [], "H3_hips_rel": [], "baseline_lerp": [], "baseline_hold_context": []}
    rng = np.random.default_rng(0)
    for name, (sk, loc) in clips.items():
        e = Encoder(sk)
        world_all = fk(loc, e.parents)
        for s in rng.integers(0, max(1, loc.shape[0] - 4 * n - 2), size=args.starts):
            ctx, tgt = world_all[s:s + 4], world_all[s + D:s + D + 1]
            inputs, (ap, aq) = e.encode(ctx, tgt, [n])
            out = sess.run(None, inputs)
            pred, ntok = out[0][0], int(out[1][0])
            assert ntok == n, f"model chose {ntok} tokens, expected {n}"
            P = pred[:4 * n, 5:92].reshape(-1, 29, 3)
            gt = aligned_gt(world_all[s:s + 4 * n], e, ap, aq)  # (4n, 30, 3)
            gt_hips = gt[:, 0]
            root_ground = np.stack([gt_hips[:, 0], np.zeros(len(gt_hips)), gt_hips[:, 2]], -1)
            cand = {
                "H1_abs_aligned": gt[:, 1:],
                "H2_root_ground_rel": gt[:, 1:] - root_ground[:, None],
                "H3_hips_rel": gt[:, 1:] - gt_hips[:, None],
            }
            for k, g in cand.items():
                hyp_errs[k].append(float(np.linalg.norm(P - g, axis=-1).mean()))
            # baselines in the SAME frame as the matching hypothesis (H2): linear interpolation between the last context
            # pose and the target pose, and "hold the last context pose"
            g2 = cand["H2_root_ground_rel"]
            a0, a1 = g2[3], g2[4 * (n - 1)]
            t = np.linspace(0, 1, 4 * n)[:, None, None]
            hyp_errs["baseline_lerp"].append(float(np.linalg.norm(a0 * (1 - t) + a1 * t - g2, axis=-1).mean()))
            hyp_errs["baseline_hold_context"].append(float(np.linalg.norm(a0[None] - g2, axis=-1).mean()))
    for k, v in hyp_errs.items():
        results["accuracy"][k] = {"mean_cm": round(100 * float(np.mean(v)), 2), "n": len(v)}
        print(f"accuracy {k:22s} MPJPE {100*np.mean(v):7.2f} cm over {len(v)} samples")

    # ---- latency: encode + ORT run + nothing else, various thread counts ----
    sk, loc = clips["walk"]
    e = Encoder(sk)
    world_all = fk(loc, e.parents)
    inputs, _ = e.encode(world_all[40:44], world_all[40 + D:40 + D + 1], [8, 9, 10, 11, 12, 13, 14])
    for th in [int(x) for x in args.threads.split(",")]:
        sess_t, ld = make_session(th)
        for _ in range(3):
            sess_t.run(None, inputs)
        ts = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            sess_t.run(None, inputs)
            ts.append((time.perf_counter() - t0) * 1000)
        ts = np.array(ts)
        results["latency"][f"threads_{th}"] = {"median_ms": round(float(np.median(ts)), 1), "p95_ms": round(float(np.percentile(ts, 95)), 1), "min_ms": round(float(ts.min()), 1), "load_s": round(ld, 1)}
        print(f"threads {th:2d}: median {np.median(ts):7.1f} ms  p95 {np.percentile(ts,95):7.1f} ms  min {ts.min():7.1f} ms  (load {ld:.1f}s)")
        del sess_t
    (ROOT / "cpu_probe/results.json").write_text(json.dumps(results, indent=1))
    print("wrote cpu_probe/results.json")


if __name__ == "__main__":
    main()

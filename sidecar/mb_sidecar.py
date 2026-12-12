"""MotionBricks sidecar for Latent Matter (CPU only, no GPU needed).

Runs NVlabs MotionBricks through the ONNX CPU path (cpu_probe/probe_cpu.py in the motionbricks checkout) and serves
voxelized body poses to the Latent Matter page / headless tests over plain HTTP (stdlib only, CORS open for localhost use).

Run (from the project dir; uses the motionbricks venv, which has onnxruntime/warp/scipy):
    C:\\Users\\emman\\Downloads\\motionbricks\\.cpu-venv\\Scripts\\python.exe sidecar\\mb_sidecar.py [--port 8766] [--threads 4] [--all-clips]
--all-clips loads every SOMA clip (38, named by file stem, e.g. "idle_loop_001__A268") instead of the 4 default ones (walk, jump_over_obstacle,
sit_on_chair, idle: the names the page's dropdowns use). Two behaviour clips are always added under aliases: hurdle_jump (0.75 m jump, no hand) and duck (bend down
under an obstacle); the arena gates use them. Clips that fail to load or have a different skeleton indexing are skipped and listed in /health.
NOTE: the repo's clips are Git LFS objects; if /health shows many skipped clips with "could not broadcast", run `git lfs pull --include="assets/motions/soma/**"`
in the motionbricks checkout (the files were 131-byte pointer stubs until fetched on 2026-12-01).

Endpoints
    GET  /health    -> {ok, threads, clips:{name:frames@30Hz}, n, voxel_m, fidelity:{...}}
    POST /generate  -> JSON body {context:{clip,start}, target:{clip,frame,dx?,dz?}, tokens?:6..16, fid?:"thin"|"chunky"}
                       MotionBricks takes 4 context frames of `context.clip` from `start` and one target pose (frame `frame` of
                       `target.clip`, re-placed to stand dx,dz metres ahead/aside of the context in the context's heading frame,
                       facing the same way) and generates 4*tokens frames at 30 Hz between them.
                       Response {frames, n, shape:'z-major (z*N+y)*N+x', voxel_m, ground_row, gen_ms, vox_ms, data: base64 uint8
                       (frames*N^3, 1 = matter)}.
    POST /chain/start -> {context:{clip,start}, fid?} -> {session, 4 context frames, root}. Starts continuous generation.
    POST /chain/step  -> {session, target:{clip,frame,dx,dz,yaw}, tokens?:6..16 (default 8)}: the context is the last 4 generated
                       frames (re-aligned to the world frame), the target stands dx,dz ahead/aside and is turned by yaw (rad, +left).
                       Response: 4*tokens-4 NEW frames as EGOCENTRIC voxels (body de-rotated to face +x, centred on its own root, one
                       fixed vertical offset per session), root [[x,y,z,heading]] per frame in the world frame (origin = last start-context
                       root, forward +x; heading h: forward = (sin h, cos h) in (x,z); +z is the right-hand side at h=pi/2), gen_ms,
                       ctx_err_cm (how far the model missed reproducing its context), clipped_frames, vox_ms.
                       The measured context mismatch is faded out over CHAIN_BLEND (12) emitted frames so chunk boundaries do not jump.
    POST /chain/end   -> {session}. Sessions are bounded (MAX_CHAINS = 16
# behaviour clips that are always available under a short name (the arena gates use them): alias -> file stem
BEHAVIOUR_CLIPS = {"hurdle_jump": "jump_over_obstacle_no_hand_0_75m_R_103__A416", "duck": "neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544"}, least recently used dropped).

Frame convention ("treadmill"): every frame is centred horizontally on the model's own predicted root ground position and uses
one fixed vertical offset for the whole sequence (feet of the lowest frame sit on `ground_row`). The body therefore does not
translate across the grid between frames; only the limbs move. (export_bodies.py instead re-centred each frame on its own
bounding box, which would make the whole body jitter in a continuous stream.)
"""
import argparse
import base64
import json
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

MB_ROOT = Path(os.environ.get("MOTIONBRICKS_ROOT", r"C:\Users\emman\Downloads\motionbricks"))
sys.path.insert(0, str(MB_ROOT / "cpu_probe"))
from probe_cpu import CLIPS, JOINTS, ROOT, Encoder, fk, heading, load_bvh, make_session, qinv, qmul, qrot  # noqa: E402
from voxelize_probe import BONES, J, N, body_points  # noqa: E402

VOXEL = 0.08  # metres per voxel (a ~1.7 m body is ~21 voxels tall inside the 28^3 grid, see voxelize_probe.py)
FIDELITY = {"thin": 1.0, "chunky": 1.5}  # minimum limb radius in voxels (the two bodies the world search selected)
GROUND_ROW = 2  # grid row (y index) the lowest foot of the sequence sits on
MAX_CHAINS = 16
# behaviour clips that are always available under a short name (the arena gates use them): alias -> file stem
BEHAVIOUR_CLIPS = {"hurdle_jump": "jump_over_obstacle_no_hand_0_75m_R_103__A416", "duck": "neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544"}
CHAIN_BLEND = 12  # frames over which the context-reproduction offset is faded out at the start of each chained chunk
HEAD_R = 0.10


def yaw_quat(a):
    """Rotation by a radians about +y (xyzw). A rotation by +a about +y increases the heading h of probe_cpu.heading() by a."""
    return np.array([0.0, np.sin(a / 2), 0.0, np.cos(a / 2)], np.float32)


def rot6_to_quat(r6):
    """(...,6) [x-axis, y-axis of the rotation matrix] (the encoder's layout) -> unit quaternion xyzw, via Gram-Schmidt + Shepperd's method."""
    xa, ya = r6[..., :3], r6[..., 3:6]
    x = xa / np.maximum(np.linalg.norm(xa, axis=-1, keepdims=True), 1e-9)
    y = ya - (x * ya).sum(-1, keepdims=True) * x
    y = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-9)
    z = np.cross(x, y)
    m = np.stack([x, y, z], -1)  # m[..., i, j] = component i of basis vector j
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = (m[..., i, j] for i in range(3) for j in range(3))
    tr = m00 + m11 + m22
    # Shepperd: pick the branch whose diagonal term (trace, m00, m11, m22) is largest; every branch yields (x, y, z, w)
    sel = np.argmax(np.stack([tr, m00, m11, m22], -1), -1)
    s0 = np.sqrt(np.maximum(1 + tr, 1e-12)) * 2
    q0 = np.stack([(m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0, s0 / 4], -1)
    s1 = np.sqrt(np.maximum(1 + m00 - m11 - m22, 1e-12)) * 2
    q1 = np.stack([s1 / 4, (m01 + m10) / s1, (m02 + m20) / s1, (m21 - m12) / s1], -1)
    s2 = np.sqrt(np.maximum(1 - m00 + m11 - m22, 1e-12)) * 2
    q2 = np.stack([(m01 + m10) / s2, s2 / 4, (m12 + m21) / s2, (m02 - m20) / s2], -1)
    s3 = np.sqrt(np.maximum(1 - m00 - m11 + m22, 1e-12)) * 2
    q3 = np.stack([(m02 + m20) / s3, (m12 + m21) / s3, s3 / 4, (m10 - m01) / s3], -1)
    q = np.choose(sel[..., None], [q0, q1, q2, q3])
    return (q / np.linalg.norm(q, axis=-1, keepdims=True)).astype(np.float32)


def discover_clips():
    """Every SOMA BVH under assets/motions/soma, named by file stem (stems are checked to be unique)."""
    out = {}
    for p in sorted((ROOT / "assets/motions/soma").rglob("*.bvh")):
        if p.stem in out:
            raise RuntimeError(f"duplicate clip name {p.stem}")
        out[p.stem] = str(p.relative_to(ROOT))
    return out


class Engine:
    def __init__(self, threads, all_clips=False, learned_dir=None):
        self.lock = threading.Lock()  # one ONNX run at a time (the session is shared)
        self.chains = OrderedDict()  # chain sessions (id -> state), oldest dropped beyond MAX_CHAINS
        self.chain_lock = threading.Lock()  # a session's context must not be advanced by two requests at once
        self.sess, load_s = make_session(threads)
        self.threads = threads
        self.learned, self.learned_error = None, None  # the learned pose/motion model (ONNX), optional
        mdir = Path(learned_dir) if learned_dir else Path(__file__).resolve().parent / "learned"
        if (mdir / "meta.json").exists():
            try:
                from learned import LearnedModel
                self.learned = LearnedModel(mdir, threads=max(1, threads // 2))
            except Exception as e:  # a broken model directory must not take MotionBricks down
                self.learned_error = f"{type(e).__name__}: {e}"
        else:
            self.learned_error = f"no model in {mdir} (run motionbricks/cpu_probe/export_onnx.py)"
        self.learned_lock = threading.Lock()
        self.load_s = load_s
        self.clips = {}
        self.skipped = {}
        found = discover_clips()
        clip_files = dict(found) if all_clips else dict(CLIPS)
        for alias, stem in BEHAVIOUR_CLIPS.items():
            if stem in found:
                clip_files[alias] = found[stem]
        for name, rel in clip_files.items():
            try:
                c = load_bvh(ROOT / rel)
                loc = c.poses.numpy()[:: int(round(c.sample_rate / 30))]
                enc = Encoder(c.skeleton)
                if loc.shape[0] < 20:
                    raise ValueError(f"only {loc.shape[0]} frames at 30 Hz")
                self.clips[name] = {"enc": enc, "world": fk(loc, enc.parents), "frames": int(loc.shape[0])}
            except Exception as e:  # one odd clip must not take the sidecar down
                self.skipped[name] = f"{type(e).__name__}: {e}"
        if not self.clips:
            raise RuntimeError("no clips could be loaded")
        ref = next(iter(self.clips.values()))["enc"]
        for name in list(self.clips):  # clips are mixed in one encode() call, so joint indexing must be identical
            c = self.clips[name]
            if c["enc"].m2p != ref.m2p or c["enc"].parents != ref.parents or (c["enc"].rl, c["enc"].ll) != (ref.rl, ref.ll):
                self.skipped[name] = "different skeleton indexing; cannot mix clips in one generation"
                del self.clips[name]

    def place_target(self, ctx_enc, ctx_last, tgt_clip, frame, dx, dz, yaw=0.0):
        """Re-express a target-clip pose in the context's aligned frame: stand dx (heading axis) / dz metres from the context root.
        yaw (radians, about +y) turns the target away from the context heading; 0 = same heading, > 0 = turn left (see CONVENTIONS)."""
        te = self.clips[tgt_clip]["enc"]
        tw = self.clips[tgt_clip]["world"][frame]  # (J,7)
        apt, aqt = te.alignment(tw)
        ap, aq = ctx_enc.alignment(ctx_last)
        pos_al = qrot(qinv(aqt), tw[:, :3] - apt)
        rot_al = qmul(qinv(aqt), tw[:, 3:])
        off = np.array([dx, 0.0, dz], np.float32)
        qy = yaw_quat(yaw)
        out = np.empty_like(tw)
        out[:, :3] = ap + qrot(aq, qrot(qy, pos_al) + off)
        out[:, 3:] = qmul(aq, qmul(qy, rot_al))
        return out

    def generate(self, ctx_clip, start, tgt_clip, frame, tokens, dx, dz):
        c = self.clips[ctx_clip]
        if not (0 <= start <= c["frames"] - 4):
            raise ValueError(f"context.start must be in [0,{c['frames'] - 4}] for {ctx_clip}")
        if not (0 <= frame < self.clips[tgt_clip]["frames"]):
            raise ValueError(f"target.frame must be in [0,{self.clips[tgt_clip]['frames'] - 1}] for {tgt_clip}")
        if not (6 <= tokens <= 16):
            raise ValueError("tokens must be in [6,16]")
        ctx = c["world"][start:start + 4]
        tgt = self.place_target(c["enc"], ctx[3], tgt_clip, frame, dx, dz)[None]
        inputs, _ = c["enc"].encode(ctx, tgt, [tokens])
        with self.lock:
            t0 = time.perf_counter()
            out = self.sess.run(None, inputs)[0][0, :4 * tokens]
            gen_ms = (time.perf_counter() - t0) * 1000
        return out[:, 0:3], out[:, 5:92].reshape(-1, 29, 3), gen_ms

    # ---- learned model (ONNX): same task as generate(), but the motion between context and goal is produced by the learned motion model ----
    def learned_generate(self, ctx_clip, start, tgt_clip, frame, tokens, dx, dz, compare=False):
        """Voxelize the 4 context frames + the placed goal pose, then let the learned model produce the rest (cpu_probe/eval_motion.py rollout).
        compare=True also runs MotionBricks on the same request (voxelized in the SAME grid) and reports IoU / root error against it."""
        if self.learned is None:
            raise LookupError("learned model not available: " + str(self.learned_error))
        c = self.clips[ctx_clip]
        if not (0 <= start <= c["frames"] - 4):
            raise ValueError(f"context.start must be in [0,{c['frames'] - 4}] for {ctx_clip}")
        if not (0 <= frame < self.clips[tgt_clip]["frames"]):
            raise ValueError(f"target.frame must be in [0,{self.clips[tgt_clip]['frames'] - 1}] for {tgt_clip}")
        if not (6 <= tokens <= 16):
            raise ValueError("tokens must be in [6,16]")
        enc, ctx = c["enc"], c["world"][start:start + 4]
        tgt = self.place_target(enc, ctx[3], tgt_clip, frame, dx, dz)
        ap, aq = enc.alignment(ctx[3])
        w = np.concatenate([ctx, tgt[None]])
        pts = qrot(qinv(aq), w[..., :3] - ap)[:, enc.m2p]  # (5,30,3) aligned frame, joint 0 = root: the layout the model outputs
        y0 = float(pts[..., 1].min()) - GROUND_ROW * VOXEL
        vox = voxelize_ego(pts, y0, "thin")
        t0 = time.perf_counter()
        with self.learned_lock:
            frames, root, _ = self.learned.rollout(vox[:4], vox[4], pts[:4, 0], pts[4, 0], tokens)
        out = {"frames": int(len(frames)), "learned_from": 4, "root": [[round(float(v), 4) for v in r] for r in root], "gen_ms": round((time.perf_counter() - t0) * 1000, 1),
               "volumes": [int(f.sum()) for f in frames], "data": base64.b64encode(frames.astype(np.uint8).tobytes()).decode()}
        if compare:
            mroot, P, mb_ms = self.generate(ctx_clip, start, tgt_clip, frame, tokens, dx, dz)
            real = voxelize_ego(np.stack([body_points(P[f], mroot[f]) for f in range(len(P))]), y0, "thin").astype(bool)
            a, b = frames[4:], real[4:]
            iou = ((a & b).sum(1) / np.maximum(1, (a | b).sum(1))).tolist()
            err = np.linalg.norm((root - mroot)[4:][:, [0, 2]], axis=1) * 100
            out["compare"] = {"iou": [round(v, 4) for v in iou], "mean_iou": round(float(np.mean(iou)), 4), "root_ade_cm": round(float(err.mean()), 1),
                              "root_final_cm": round(float(err[-1]), 1), "motionbricks_ms": round(mb_ms, 1)}
        return out
    # ---- chained generation: the output is in the input feature space, so the last 4 generated frames are the next context ----
    def to_world(self, enc, out, ap, aq):
        """ONNX output rows (T,>=272) in the aligned frame (ap, aq) -> world poses (T, skeleton joints, 7). Unused skeleton joints stay at identity."""
        T = len(out)
        root, P, r6 = out[:, 0:3], out[:, 5:92].reshape(T, 29, 3), out[:, 92:272].reshape(T, 30, 6)
        pos = np.empty((T, 30, 3), np.float32)
        pos[:, 0] = root
        pos[:, 1:] = P + np.stack([root[:, 0], np.zeros(T, np.float32), root[:, 2]], -1)[:, None]
        w = np.zeros((T, len(enc.parents), 7), np.float32)
        w[..., 6] = 1.0
        w[:, enc.m2p, :3] = ap + qrot(aq, pos)
        w[:, enc.m2p, 3:] = qmul(aq, rot6_to_quat(r6))
        return w

    def chain_start(self, clip, start, fid):
        """New chain session: world frame = the aligned frame of the context's last frame (origin there, forward = +x)."""
        c = self.clips[clip]
        if not (0 <= start <= c["frames"] - 4):
            raise ValueError(f"context.start must be in [0,{c['frames'] - 4}] for {clip}")
        enc = c["enc"]
        ctx = c["world"][start:start + 4]
        ap, aq = enc.alignment(ctx[3])
        w = np.empty_like(ctx)
        w[..., :3] = qrot(qinv(aq), ctx[..., :3] - ap)
        w[..., 3:] = qmul(qinv(aq), ctx[..., 3:])
        pts = w[:, enc.m2p, :3]
        sess = {"ctx": w, "enc": enc, "fid": fid, "y0": float(pts[..., 1].min()) - GROUND_ROW * VOXEL, "steps": 0, "t": time.time()}
        return sess, w

    def chain_step(self, sess, tgt_clip, frame, tokens, dx, dz, yaw):
        """Generate 4*tokens frames from the session context towards a target pose (frame of tgt_clip, dx/dz metres ahead/right of the
        current root, turned by yaw), keep the last 4 frames as the next context. Returns (new frames' world poses = frames 4..4n-1, diagnostics)."""
        if not (0 <= frame < self.clips[tgt_clip]["frames"]):
            raise ValueError(f"target.frame must be in [0,{self.clips[tgt_clip]['frames'] - 1}] for {tgt_clip}")
        if not (6 <= tokens <= 16):
            raise ValueError("tokens must be in [6,16]")
        enc, ctx = sess["enc"], sess["ctx"]
        tgt = self.place_target(enc, ctx[3], tgt_clip, frame, dx, dz, yaw)[None]
        inputs, (ap, aq) = enc.encode(ctx, tgt, [tokens])
        with self.lock:
            t0 = time.perf_counter()
            out = self.sess.run(None, inputs)[0][0, :4 * tokens]
            gen_ms = (time.perf_counter() - t0) * 1000
        if not np.isfinite(out).all():
            raise FloatingPointError("model produced non-finite output")
        w = self.to_world(enc, out, ap, aq)
        pm, cm = w[:4, enc.m2p, :3], ctx[:, enc.m2p, :3]
        sess["ctx"] = w[-4:].copy()  # the model's own frames are the next context, uncorrected
        # The model reproduces its context only to ~2-3 cm, so frame 4 would start from the model's offset estimate of the previous pose
        # (a one-frame jump of ~2 cm on top of ~2 cm/frame motion). Remove that offset from the emitted frames with a fading correction.
        t = np.arange(4, 4 * tokens) - 3
        a = np.where(t < CHAIN_BLEND, 0.5 * (1 + np.cos(np.pi * np.minimum(t, CHAIN_BLEND) / CHAIN_BLEND)), 0.0).astype(np.float32)
        emit = w[4:].copy()
        emit[:, enc.m2p, :3] += a[:, None, None] * (cm[3] - pm[3])[None]
        sess["steps"] += 1
        sess["t"] = time.time()
        return emit, {"gen_ms": gen_ms, "ctx_err_cm": float(np.linalg.norm(pm - cm, axis=-1).mean() * 100)}

    # ---- chained generation with the LEARNED model (v3): the same session / command interface, but the frames come from the learned motion step on its own state ----
    def learned_chain_start(self, clip, start, fid):
        if self.learned is None or self.learned.step3 is None:
            raise LookupError("learned turning model (v3) not available: " + str(self.learned_error or "no motion_step3.onnx in the model directory"))
        if fid != "thin":
            raise ValueError("the learned model was trained on the thin body only (fid must be 'thin')")
        sess, w = self.chain_start(clip, start, fid)
        pts, h, root = egocentric_points(sess["enc"], w)
        vox = voxelize_ego(pts, sess["y0"], fid)
        with self.learned_lock:
            sess["lstate"] = self.learned.chain_init(vox, root, h)
        sess["backend"] = "learned"
        sess["ref"] = w[3].copy()  # place_target reference (only used to build the goal pose; the goal voxels do not depend on it)
        return sess, w, vox, root, h

    def learned_chain_step(self, sess, tgt_clip, frame, tokens, dx, dz, yaw):
        """Command = the MotionBricks one (target pose frame of tgt_clip, dx ahead / dz right of the CURRENT root, yaw left), re-applied at the learned model's own pose:
        goal voxels = the target pose voxelized egocentrically (heading independent), goal root = own root + dx forward + dz right at the target's absolute height,
        goal heading = own heading + yaw (the exact relation the training data has: cpu_probe/gen_chain_data.py)."""
        if sess.get("backend") != "learned":
            raise ValueError("this session was not started with /learned/chain/start")
        if not (0 <= frame < self.clips[tgt_clip]["frames"]):
            raise ValueError(f"target.frame must be in [0,{self.clips[tgt_clip]['frames'] - 1}] for {tgt_clip}")
        if not (6 <= tokens <= 16):
            raise ValueError("tokens must be in [6,16]")
        enc, st = sess["enc"], sess["lstate"]
        tgt = self.place_target(enc, sess["ref"], tgt_clip, frame, 0.0, 0.0, 0.0)[None]
        pts, _, groot = egocentric_points(enc, tgt)
        gvox = voxelize_ego(pts, sess["y0"], sess["fid"])[0]
        pos, h = st["rhist"][-1], float(st["hhist"][-1])
        gpos = np.array([pos[0] + dx * np.sin(h) - dz * np.cos(h), float(groot[0, 1]), pos[2] + dx * np.cos(h) + dz * np.sin(h)], np.float32)
        with self.learned_lock:
            t0 = time.perf_counter()
            frames, root, hs = self.learned.chain_step(st, gvox, gpos, h + yaw, tokens)
            gen_ms = (time.perf_counter() - t0) * 1000
        sess["steps"] += 1
        sess["t"] = time.time()
        return frames.astype(np.uint8), root, ((hs + np.pi) % (2 * np.pi) - np.pi), {"gen_ms": gen_ms, "ctx_err_cm": 0.0}


def egocentric_points(enc, w):
    """World poses (T, joints, 7) -> (pts (T,30,3) with every frame de-rotated about its own root so the body faces +x, heading (T,) world, root (T,3))."""
    pts = w[:, enc.m2p, :3].copy()
    h = heading(pts[:, JOINTS.index("RightLeg")], pts[:, JOINTS.index("LeftLeg")])
    root = pts[:, 0].copy()
    for f in range(len(pts)):
        q = qinv(yaw_quat(float(h[f] - np.pi / 2)))
        d = pts[f] - np.array([root[f, 0], 0.0, root[f, 2]], np.float32)
        pts[f] = qrot(q, d) + np.array([root[f, 0], 0.0, root[f, 2]], np.float32)
    return pts, h, root


def voxelize_ego(pts, y0, fid):
    """Egocentric frames (T,30,3) -> (T, N^3) uint8, z-major, grid centred horizontally on each frame's own root, fixed vertical offset y0."""
    mr = FIDELITY[fid]
    return np.stack([voxelize_fixed(p, float(p[0, 0]), float(p[0, 2]), y0, VOXEL, mr).transpose(2, 1, 0).astype(np.uint8).ravel() for p in pts])


def chain_payload(engine, sess, w, diag, joints=False):
    """Voxelize world poses egocentrically (fixed vertical offset of the session) and describe the root path in the world frame."""
    t0 = time.perf_counter()
    pts, h, root = egocentric_points(sess["enc"], w)
    vox = voxelize_ego(pts, sess["y0"], sess["fid"])
    extra = {"joints": np.round(w[:, sess["enc"].m2p, :3], 3).tolist(), "joint_names": JOINTS} if joints else {}
    return vox_payload(sess, vox, root, h, diag, t0, extra)


def vox_payload(sess, vox, root, h, diag, t0, extra):
    """Chain response from egocentric voxels (T, N^3) + world roots (T,3) + headings (T,): shared by the MotionBricks and the learned backend."""
    g = vox.reshape(len(vox), N, N, N)  # (T, z, y, x)
    clipped = int(sum(bool(f[0].any() or f[-1].any() or f[:, 0].any() or f[:, -1].any() or f[:, :, 0].any() or f[:, :, -1].any()) for f in g))
    return {"frames": int(len(vox)), "n": N, "shape": "z-major (z*N+y)*N+x", "voxel_m": VOXEL, "ground_row": GROUND_ROW, "fid": sess["fid"],
            "frame": "egocentric: centred on each frame's own root, body facing +x, fixed vertical offset per session",
            "root": [[round(float(r[0]), 4), round(float(r[1]), 4), round(float(r[2]), 4), round(float(a), 4)] for r, a in zip(root, h)],
            "heading_convention": "forward = (sin h, cos h) in (x, z); y up; z is to the right of travel at h = pi/2 (+x); yaw > 0 turns left",
            "volumes": [int(v.sum()) for v in vox], "clipped_frames": clipped, "steps": sess["steps"],
            "gen_ms": round(diag.get("gen_ms", 0.0), 1), "ctx_err_cm": round(diag.get("ctx_err_cm", 0.0), 2),
            "vox_ms": round((time.perf_counter() - t0) * 1000, 1), "data": base64.b64encode(vox.tobytes()).decode(),
            "y0": round(sess["y0"], 4), "backend": sess.get("backend", "motionbricks"), **extra}


def voxelize_fixed(pts, cx, cz, y0, voxel, min_radius_vox):
    """Capsule-union occupancy in the treadmill frame. Returns bool (x,y,z)."""
    axes = [(np.arange(N) - (N - 1) / 2) * voxel + cx, y0 + np.arange(N) * voxel, (np.arange(N) - (N - 1) / 2) * voxel + cz]
    origin = np.array([axes[0][0], axes[1][0], axes[2][0]], np.float32)
    occ = np.zeros((N, N, N), bool)
    mr = min_radius_vox * voxel

    def stamp(pa, pb, r):
        """Union a capsule (segment pa-pb, radius r) into occ, evaluating only the voxels inside its bounding box."""
        lo = np.clip(np.floor((np.minimum(pa, pb) - r - origin) / voxel).astype(int), 0, N - 1)
        hi = np.clip(np.ceil((np.maximum(pa, pb) + r - origin) / voxel).astype(int) + 1, 0, N)
        if (hi <= lo).any():
            return
        g = np.stack(np.meshgrid(*[axes[a][lo[a]:hi[a]] for a in range(3)], indexing="ij"), -1)
        ab = pb - pa
        t = np.clip(((g - pa) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= np.linalg.norm(g - (pa + t[..., None] * ab), axis=-1) <= r

    for a, b, r in BONES:
        stamp(pts[J[a]], pts[J[b]], max(r, mr))
    hc = pts[J["Head"]] + np.array([0, .07, 0], np.float32)
    stamp(hc, hc, max(HEAD_R, mr))
    return occ


def voxelize_sequence(root, P, fid):
    pts = [body_points(P[f], root[f]) for f in range(len(P))]
    ymin = min(float(p[:, 1].min()) for p in pts)
    y0 = ymin - GROUND_ROW * VOXEL
    mr = FIDELITY[fid]
    return np.stack([voxelize_fixed(p, float(p[0, 0]), float(p[0, 2]), y0, VOXEL, mr).transpose(2, 1, 0).astype(np.uint8).ravel() for p in pts])


def make_handler(engine):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            sys.stderr.write("[sidecar] " + fmt % a + "\n")

        def _send(self, code, obj):
            body = b"" if code == 204 else json.dumps(obj).encode()  # 204 must not carry a body (CORS preflight)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self._send(204, {})

        def do_GET(self):
            if self.path.split("?")[0] == "/health":
                self._send(200, {"ok": True, "threads": engine.threads, "model_load_s": round(engine.load_s, 2), "n": N, "voxel_m": VOXEL, "ground_row": GROUND_ROW,
                                 "fidelity": FIDELITY, "tokens": [6, 16], "clips": {k: v["frames"] for k, v in engine.clips.items()}, "skipped": engine.skipped,
                                 "learned": ({"latent": engine.learned.L, "motion_steps_trained": engine.learned.meta.get("motion_steps_trained")} if engine.learned else None),
                                 "learned_error": engine.learned_error})
            else:
                self._send(404, {"error": "not found"})

        def _chain(self, route, req):
            """POST /chain/start|step|end (MotionBricks) and /learned/chain/start|step|end (learned v3 model, same payloads): continuous generation in an egocentric voxel frame + world root path."""
            learned = route.startswith("/learned")
            route = route[len("/learned"):] if learned else route
            if route == "/chain/start":
                fid = req.get("fid", "thin")
                if fid not in FIDELITY:
                    raise ValueError(f"fid must be one of {sorted(FIDELITY)}")
                clip = req.get("context", {}).get("clip")
                if clip not in engine.clips:
                    raise ValueError(f"context.clip must be one of {sorted(engine.clips)}")
                if learned:
                    sess, w, vox, root, h = engine.learned_chain_start(clip, int(req["context"].get("start", 0)), fid)
                else:
                    sess, w = engine.chain_start(clip, int(req["context"].get("start", 0)), fid)
                sid = uuid.uuid4().hex[:12]
                with engine.chain_lock:
                    engine.chains[sid] = sess
                    while len(engine.chains) > MAX_CHAINS:
                        engine.chains.popitem(last=False)
                return {"session": sid, **(vox_payload(sess, vox, root, h, {}, time.perf_counter(), {}) if learned else chain_payload(engine, sess, w, {}))}
            if route == "/chain/end":
                with engine.chain_lock:
                    return {"ended": engine.chains.pop(str(req.get("session")), None) is not None}
            sid = str(req.get("session"))
            with engine.chain_lock:
                sess = engine.chains.get(sid)
                if sess is None:
                    raise LookupError(f"unknown or expired session {sid!r} (start one with /chain/start)")
                engine.chains.move_to_end(sid)
                tgt = req["target"]
                if tgt.get("clip") not in engine.clips:
                    raise ValueError(f"target.clip must be one of {sorted(engine.clips)}")
                vals = [float(tgt.get(k, 0.0)) for k in ("dx", "dz", "yaw")]
                if not all(np.isfinite(vals)) or max(abs(vals[0]), abs(vals[1])) > 6.0 or abs(vals[2]) > np.pi:
                    raise ValueError("target dx, dz must be finite within +-6 m and yaw within +-pi")
                if learned:
                    vox, root, hs, diag = engine.learned_chain_step(sess, tgt["clip"], int(tgt["frame"]), int(req.get("tokens", 8)), *vals)
                elif sess.get("backend") == "learned":
                    raise ValueError("this session was started with /learned/chain/start: step it with /learned/chain/step")
                else:
                    w, diag = engine.chain_step(sess, tgt["clip"], int(tgt["frame"]), int(req.get("tokens", 8)), *vals)
            if learned:
                return vox_payload(sess, vox, root, hs, diag, time.perf_counter(), {})
            return chain_payload(engine, sess, w, diag, bool(req.get("joints", False)))

        def do_POST(self):
            route = self.path.split("?")[0]
            if route in ("/chain/start", "/chain/step", "/chain/end", "/learned/chain/start", "/learned/chain/step", "/learned/chain/end"):
                try:
                    return self._send(200, self._chain(route, json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0")) or 0) or b"{}")))
                except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:  # KeyError (missing field) is a LookupError: it must be answered first
                    return self._send(400, {"error": f"{type(e).__name__}: {e}"})
                except LookupError as e:
                    return self._send(404, {"error": str(e)})
                except Exception as e:
                    sys.stderr.write(f"[sidecar] chain failed: {type(e).__name__}: {e}\n")
                    return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            if route == "/learned":
                try:
                    req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0")) or 0) or b"{}")
                    ctx, tgt = req["context"], req["target"]
                    for k, d in (("context", ctx), ("target", tgt)):
                        if d.get("clip") not in engine.clips:
                            raise ValueError(f"{k}.clip must be one of {sorted(engine.clips)}")
                    if req.get("fid", "thin") != "thin":
                        raise ValueError("the learned model was trained on the thin body only (fid must be 'thin')")
                    dx, dz = float(tgt.get("dx", 0.0)), float(tgt.get("dz", 0.0))
                    if not (np.isfinite(dx) and np.isfinite(dz)) or max(abs(dx), abs(dz)) > 6.0:
                        raise ValueError("target dx, dz must be finite within +-6 m")
                    res = engine.learned_generate(ctx["clip"], int(ctx.get("start", 0)), tgt["clip"], int(tgt["frame"]), int(req.get("tokens", 10)), dx, dz, bool(req.get("compare", False)))
                    return self._send(200, {"n": N, "shape": "z-major (z*N+y)*N+x", "voxel_m": VOXEL, "ground_row": GROUND_ROW, "fid": "thin", **res})
                except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:  # KeyError (missing field) is a LookupError: it must be answered first
                    return self._send(400, {"error": f"{type(e).__name__}: {e}"})
                except LookupError as e:
                    return self._send(404, {"error": str(e)})
                except Exception as e:
                    sys.stderr.write(f"[sidecar] learned failed: {type(e).__name__}: {e}\n")
                    return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            if route != "/generate":
                return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0")) or 0) or b"{}")
                ctx, tgt = req["context"], req["target"]
                for k, d in (("context", ctx), ("target", tgt)):
                    if d.get("clip") not in engine.clips:
                        raise ValueError(f"{k}.clip must be one of {sorted(engine.clips)}")
                fid = req.get("fid", "thin")
                if fid not in FIDELITY:
                    raise ValueError(f"fid must be one of {sorted(FIDELITY)}")
                root, P, gen_ms = engine.generate(ctx["clip"], int(ctx.get("start", 0)), tgt["clip"], int(tgt["frame"]), int(req.get("tokens", 10)),
                                                  float(tgt.get("dx", 0.0)), float(tgt.get("dz", 0.0)))
                t0 = time.perf_counter()
                vox = voxelize_sequence(root, P, fid)
                vox_ms = (time.perf_counter() - t0) * 1000
                self._send(200, {"frames": int(vox.shape[0]), "n": N, "shape": "z-major (z*N+y)*N+x", "voxel_m": VOXEL, "ground_row": GROUND_ROW, "fid": fid,
                                 "gen_ms": round(gen_ms, 1), "vox_ms": round(vox_ms, 1), "volumes": [int(v.sum()) for v in vox],
                                 "data": base64.b64encode(vox.tobytes()).decode()})
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
                self._send(400, {"error": f"{type(e).__name__}: {e}"})
            except Exception as e:  # keep the server alive, report the failure to the client
                sys.stderr.write(f"[sidecar] generate failed: {type(e).__name__}: {e}\n")
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--all-clips", action="store_true", help="load every SOMA clip (named by file stem) instead of the 4 default ones")
    ap.add_argument("--learned-dir", default=None, help="folder with the exported learned ONNX models (default: sidecar/learned)")
    a = ap.parse_args()
    eng = Engine(a.threads, a.all_clips, a.learned_dir)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(eng))
    print(f"[sidecar] MotionBricks CPU ready on http://{a.host}:{a.port} (model load {eng.load_s:.1f}s, {a.threads} threads, {len(eng.clips)} clips, skipped {eng.skipped}, learned model: {"loaded" if eng.learned else eng.learned_error})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

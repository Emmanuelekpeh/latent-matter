"""The learned pose + motion model (exported by motionbricks/cpu_probe/export_onnx.py) running on onnxruntime CPU inside the sidecar. No torch needed.

Pipeline (mirrors cpu_probe/eval_motion.py exactly): the 4 context frames and the goal pose are voxelized by the sidecar and encoded to latents;
a closed loop of the learned motion step then produces the latent of every following frame (no per-frame guide: only the goal latent, the commanded
goal root offset and the time-to-go), and the pose decoder turns each latent back into a 28^3 occupancy. The root path is integrated from the
learned root velocity. Files in the model directory: pose_encoder.onnx, pose_decoder.onnx, motion_step.onnx, meta.json.
v3 (turning + chaining, motion_step3.onnx + meta3.json, optional): `chain_init` / `chain_step` keep the model's OWN last 4 latents / root positions / headings as the state, take a
goal (voxels, world root, world heading) and return voxels + root + heading for 4*tokens-4 frames. body_features / body_integrate are the numpy twins of
cpu_probe/lm_models.body_feats / body_step (export_onnx3.py checks them against torch).
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

HIST = 4  # MotionBricks context length, and the history the motion step was trained with
ROOT_F = 17  # MotionNet3 body-frame root features
FPS = 30.0


def body_features(rhist, hhist, rgoal, hgoal):
    """numpy twin of lm_models.body_feats for one sample (sign = +1): rhist [4,3] world root oldest..newest, hhist [4] unwrapped heading, rgoal [3], hgoal -> [ROOT_F] float32."""
    h = float(hhist[-1])
    f = np.array([np.sin(h), np.cos(h)]); r = np.array([-np.cos(h), np.sin(h)])

    def body(d):
        return np.array([d[[0, 2]] @ f, d[1], d[[0, 2]] @ r])

    pos = np.asarray(rhist[-1], np.float64)
    past = [body(pos - rhist[-1 - k]) * (FPS / k) for k in (1, 2, 3)]
    hr = [(h - float(hhist[-1 - k])) * (FPS / k) for k in (1, 2, 3)]
    g = body(np.asarray(rgoal, np.float64) - pos)
    return np.concatenate([*past, hr, [pos[1]], g, [(float(hgoal) - h + np.pi) % (2 * np.pi) - np.pi]]).astype(np.float32)


def body_integrate(rpos, h, out):
    """numpy twin of lm_models.body_step (sign = +1): out = (fwd, up, right m/s, heading rate rad/s) -> next world position [3] and heading."""
    f = np.array([np.sin(h), np.cos(h)]); r = np.array([-np.cos(h), np.sin(h)])
    dxz = out[0] * f + out[2] * r
    return np.asarray(rpos, np.float64) + np.array([dxz[0], out[1], dxz[1]]) / FPS, h + out[3] / FPS


class LearnedModel:
    def __init__(self, model_dir, threads=2):
        d = Path(model_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.log_severity_level = 3
        self.enc, self.dec, self.step = (ort.InferenceSession(str(d / f), so, providers=["CPUExecutionProvider"]) for f in ("pose_encoder.onnx", "pose_decoder.onnx", "motion_step.onnx"))
        self.L = int(self.meta["latent"])
        self.n = int(self.meta["grid"])
        self.thr = float(self.meta["thr"])
        self.zmu = np.asarray(self.meta["zmu"], np.float32)
        self.zsd = np.asarray(self.meta["zsd"], np.float32)
        if self.zmu.shape != (self.L,) or self.zsd.shape != (self.L,):
            raise ValueError("meta.json normalisation does not match the latent size")
        self.step3, self.meta3 = None, None  # v3 (turning + chaining) is optional
        if (d / "motion_step3.onnx").exists() and (d / "meta3.json").exists():
            self.meta3 = json.loads((d / "meta3.json").read_text())
            if not (np.allclose(self.meta3["zmu"], self.zmu) and np.allclose(self.meta3["zsd"], self.zsd)):
                raise ValueError("motion_step3 was trained with a different latent normalisation than the exported pose encoder/decoder")
            self.step3 = ort.InferenceSession(str(d / "motion_step3.onnx"), so, providers=["CPUExecutionProvider"])

    def encode(self, vox):
        """vox [B, n^3] 0/1 (z-major, as the sidecar serves it) -> normalised latents [B, L]."""
        x = np.ascontiguousarray(vox, np.float32).reshape(-1, 1, self.n, self.n, self.n)
        z = self.enc.run(None, {"occ": x})[0]
        return ((z - self.zmu) / self.zsd).astype(np.float32)

    def decode(self, zn):
        """normalised latents [B, L] -> bool occupancy [B, n^3] (sigmoid(logit) > the AE's validated threshold)."""
        z = (np.asarray(zn, np.float32) * self.zsd + self.zmu).astype(np.float32)
        out = []
        for i in range(0, len(z), 32):
            logit = self.dec.run(None, {"z": z[i:i + 32]})[0].reshape(len(z[i:i + 32]), -1)
            out.append(logit > np.log(self.thr / (1.0 - self.thr)))
        return np.concatenate(out)

    def rollout(self, ctx_vox, goal_vox, ctx_root, goal_root, tokens):
        """Closed-loop generation of 4*tokens frames. ctx_vox [4, n^3], goal_vox [n^3], ctx_root [4,3] and goal_root [3] in the aligned frame (m).
        Returns (frames bool [4*tokens, n^3], the first 4 = the given context; root [4*tokens, 3] m; z normalised latents [4*tokens, L])."""
        if len(ctx_vox) != HIST or len(ctx_root) != HIST:
            raise ValueError("exactly 4 context frames are needed")
        T, g = 4 * tokens, 4 * (tokens - 1)
        z = self.encode(np.concatenate([ctx_vox, goal_vox[None]]))
        zs = [z[k] for k in range(HIST)]
        hist, zg = z[:HIST][None].copy(), z[HIST][None]
        rs = [np.asarray(r, np.float32) for r in ctx_root]
        rhist = np.asarray(ctx_root, np.float32)[None].copy()
        gxz = np.asarray(goal_root, np.float32)[[0, 2]][None]
        for t in range(HIST - 1, T - 1):
            tau = np.array([(g - t) / 30.0], np.float32)
            dz, vel = self.step.run(None, {"hist": hist, "zg": zg, "tau": tau, "rhist": rhist, "rg": (gxz - rhist[:, -1, [0, 2]]).astype(np.float32)})
            zn = hist[:, -1] + dz
            rn = rhist[:, -1] + vel / 30.0
            if not (np.isfinite(zn).all() and np.isfinite(rn).all()):
                raise FloatingPointError("learned motion step produced non-finite values")
            zs.append(zn[0]); rs.append(rn[0])
            hist = np.concatenate([hist[:, 1:], zn[:, None]], 1)
            rhist = np.concatenate([rhist[:, 1:], rn[:, None]], 1)
        z_all = np.stack(zs).astype(np.float32)
        frames = self.decode(z_all)
        frames[:HIST] = np.asarray(ctx_vox, bool)  # the context frames are given, not generated
        return frames, np.stack(rs).astype(np.float32), z_all

    # ---- v3: chained generation on the model's own state ----
    def chain_init(self, ctx_vox, ctx_root, ctx_h):
        """State for a chain: the 4 context frames' voxels [4, n^3], world roots [4,3] and (unwrapped) headings [4]."""
        if self.step3 is None:
            raise LookupError("no v3 (turning) motion model in the model directory")
        if len(ctx_vox) != HIST or len(ctx_root) != HIST or len(ctx_h) != HIST:
            raise ValueError("exactly 4 context frames are needed")
        return {"hist": self.encode(ctx_vox)[None].copy(), "rhist": np.asarray(ctx_root, np.float64).copy(), "hhist": np.unwrap(np.asarray(ctx_h, np.float64))}

    def chain_step(self, st, goal_vox, gpos, gh, tokens):
        """Generate 4*tokens-4 frames from the state towards a goal (voxels [n^3], world root [3], world heading) and advance the state to the model's own last 4 frames.
        Returns (frames bool [4*tokens-4, n^3], root [4*tokens-4, 3], heading [4*tokens-4])."""
        n, g = 4 * tokens - 4, 4 * (tokens - 1)
        zg = self.encode(np.asarray(goal_vox)[None])
        hist, rhist, hhist = st["hist"].copy(), st["rhist"].copy(), st["hhist"].copy()
        # the goal heading is a branch of the angle: take the one closest to the current heading
        gh = float(hhist[-1] + (float(gh) - hhist[-1] + np.pi) % (2 * np.pi) - np.pi)
        zs, ps, hs = [], [], []
        for k in range(n):
            tau = np.array([(g - (HIST - 1 + k)) / FPS], np.float32)
            rf = body_features(rhist, hhist, gpos, gh)[None]
            dz, out = self.step3.run(None, {"hist": hist, "zg": zg, "tau": tau, "rfeat": rf})
            zn = hist[:, -1] + dz
            p, h = body_integrate(rhist[-1], hhist[-1], out[0])
            if not (np.isfinite(zn).all() and np.isfinite(p).all() and np.isfinite(h)):
                raise FloatingPointError("learned v3 motion step produced non-finite values")
            zs.append(zn[0]); ps.append(p); hs.append(h)
            hist = np.concatenate([hist[:, 1:], zn[:, None]], 1)
            rhist = np.concatenate([rhist[1:], p[None]], 0)
            hhist = np.concatenate([hhist[1:], [h]])
        st["hist"], st["rhist"], st["hhist"] = hist, rhist, hhist
        return self.decode(np.stack(zs)), np.stack(ps).astype(np.float32), np.asarray(hs, np.float32)

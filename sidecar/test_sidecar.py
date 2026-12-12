"""Offline checks for the MotionBricks sidecar (run with the motionbricks venv python; loads the ONNX model, no server needed).

    C:\\Users\\emman\\Downloads\\motionbricks\\.cpu-venv\\Scripts\\python.exe sidecar\\test_sidecar.py [learned_model_dir]
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mb_sidecar as S  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" - " + detail if detail else ""))
    if not ok:
        fails.append(name)


def brute(pts, cx, cz, y0, voxel, min_r):
    """Reference: full-grid capsule union (the pre-optimisation algorithm)."""
    N = S.N
    ax = (np.arange(N) - (N - 1) / 2) * voxel
    g = np.stack(np.meshgrid(ax + cx, y0 + np.arange(N) * voxel, ax + cz, indexing="ij"), -1)
    occ = np.zeros((N, N, N), bool)
    mr = min_r * voxel
    for a, b, r in S.BONES:
        pa, pb = pts[S.J[a]], pts[S.J[b]]
        ab = pb - pa
        t = np.clip(((g - pa) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        occ |= np.linalg.norm(g - (pa + t[..., None] * ab), axis=-1) <= max(r, mr)
    hc = pts[S.J["Head"]] + np.array([0, .07, 0], np.float32)
    occ |= np.linalg.norm(g - hc, axis=-1) <= max(S.HEAD_R, mr)
    return occ


eng = S.Engine(4, False, sys.argv[1] if len(sys.argv) > 1 else None)  # optional argument: folder with exported learned models (default sidecar/learned)
cases = [("walk", 60, "sit_on_chair", 40, 0.6, 12), ("idle", 40, "walk", 60, 1.0, 10), ("walk", 60, "jump_over_obstacle", 60, 1.0, 12), ("sit_on_chair", 20, "idle", 10, 0.0, 8)]
for ctx, st, tgt, fr, dx, tok in cases:
    root, P, gen_ms = eng.generate(ctx, st, tgt, fr, tok, dx, 0.0)
    check(f"{ctx}->{tgt}: 4*tokens frames, finite", P.shape == (4 * tok, 29, 3) and np.isfinite(P).all() and np.isfinite(root).all(), f"{P.shape} {gen_ms:.0f} ms")
    pts = [S.body_points(P[f], root[f]) for f in range(len(P))]
    y0 = min(float(p[:, 1].min()) for p in pts) - S.GROUND_ROW * S.VOXEL
    same = True
    for f in range(0, len(P), 5):
        for fid, mr in S.FIDELITY.items():
            a = S.voxelize_fixed(pts[f], float(pts[f][0, 0]), float(pts[f][0, 2]), y0, S.VOXEL, mr)
            b = brute(pts[f], float(pts[f][0, 0]), float(pts[f][0, 2]), y0, S.VOXEL, mr)
            same &= bool((a == b).all())
    check(f"{ctx}->{tgt}: bbox-restricted voxelizer == full-grid reference", same)
    t0 = time.perf_counter()
    vox = S.voxelize_sequence(root, P, "thin")
    ms = (time.perf_counter() - t0) * 1000
    check(f"{ctx}->{tgt}: voxelizing {len(P)} frames fast", ms < 2500, f"{ms:.0f} ms ({ms / len(P):.1f} ms/frame)")
    vv = vox.reshape(len(P), S.N, S.N, S.N)  # [f,z,y,x]
    clipped = int(sum(1 for g in vv if g[0].any() or g[-1].any() or g[:, 0].any() or g[:, -1].any() or g[:, :, 0].any() or g[:, :, -1].any()))
    check(f"{ctx}->{tgt}: body never touches a grid face (nothing clipped)", clipped == 0, f"{clipped}/{len(P)} frames touch")

# the first generated frame must reproduce the real context frame (model output frame 0 ~ context frame 0)
c = eng.clips["walk"]
ctx_world = c["world"][60:64]
ap, aq = c["enc"].alignment(ctx_world[3])
pos = S.qrot(S.qinv(aq), ctx_world[:, c["enc"].m2p, :3] - ap)  # (4,30,3) aligned
root, P, _ = eng.generate("walk", 60, "walk", 100, 10, 1.5, 0.0)
err = np.abs((P[:4] + np.array([0, 0, 0])) - (pos[:, 1:] - np.stack([pos[:, 0, 0], np.zeros(4), pos[:, 0, 2]], -1)[:, None])).max()
check("generation reproduces the 4 context frames (joint error < 5 cm)", err < 0.05, f"max err {err * 100:.2f} cm")

# bad input is rejected, not crashed
for bad in [dict(ctx="walk", st=-1, tgt="walk", fr=0, tok=10), dict(ctx="walk", st=0, tgt="walk", fr=9999, tok=10), dict(ctx="walk", st=0, tgt="walk", fr=0, tok=3)]:
    try:
        eng.generate(bad["ctx"], bad["st"], bad["tgt"], bad["fr"], bad["tok"], 0, 0)
        check("invalid request rejected " + str(bad), False)
    except ValueError:
        check("invalid request rejected " + str(bad), True)

# ---------------- chained generation (continuous motion, yaw targets, egocentric voxels, world root path) ----------------
from probe_cpu import JOINTS, heading, qrot as _qrot  # noqa: E402

enc = c["enc"]
rng = np.random.default_rng(0)
qq = rng.normal(size=(3000, 4)); qq /= np.linalg.norm(qq, axis=1, keepdims=True); qq[:40] = [0, 1, 0, 0]; qq[40:80] = [0, 0, 1, 0]; qq[80:120] = [1, 0, 0, 0]
qq = qq.astype(np.float32)
q2 = S.rot6_to_quat(np.concatenate([_qrot(qq, np.array([1., 0, 0], np.float32)), _qrot(qq, np.array([0., 1, 0], np.float32))], -1))
ang = np.degrees(2 * np.arccos(np.clip(np.abs((qq * q2).sum(1)), -1, 1))).max()
check("rot6 -> quaternion round trip incl. 180-degree rotations", ang < 0.2, f"max {ang:.3f} deg")

# model features -> world poses must reproduce real FK poses (the layout of the output rows == the layout of the encoder inputs)
s0 = 40
inp, (ap0, aq0) = enc.encode(c["world"][s0:s0 + 4], c["world"][s0 + 4:s0 + 8], [8])
rows = np.zeros((8, 366), np.float32)
rows[:, 0:3] = inp["global_root_values"][0][:, :3]; rows[:, 5:92] = inp["local_poses"][0][:, :87]; rows[:, 92:272] = inp["local_poses"][0][:, 87:267]
wr = eng.to_world(enc, rows, ap0, aq0)
real = c["world"][s0:s0 + 8]
perr = float(np.abs(wr[:, enc.m2p, :3] - real[:, enc.m2p, :3]).max())
rerr = float(np.degrees(2 * np.arccos(np.clip(np.abs((wr[:, enc.m2p, 3:] * real[:, enc.m2p, 3:]).sum(-1)), -1, 1))).max())
check("features -> world poses reproduce real FK (position, rotation)", perr < 1e-4 and rerr < 0.2, f"{perr:.2e} m, {rerr:.3f} deg")

TOK, DX = 8, 1.1


def run_chain(yaw, dz, chunks, clip="walk", start=40, frame=100):
    sess, w0 = eng.chain_start(clip, start, "thin")
    rootsx, hs, errs, vols, clip_n, diag_all = [], [], [], [], 0, []
    p0 = w0[3, enc.m2p[0], :3].copy()
    prev = p0
    for _ in range(chunks):
        wn, d = eng.chain_step(sess, clip, frame, TOK, DX, dz, yaw)
        pts, h, root = S.egocentric_points(enc, wn)
        v = S.voxelize_ego(pts, sess["y0"], "thin")
        g = v.reshape(len(v), S.N, S.N, S.N)
        clip_n += int(sum(1 for f in g if f[0].any() or f[-1].any() or f[:, 0].any() or f[:, -1].any() or f[:, :, 0].any() or f[:, :, -1].any()))
        rootsx.append(root[-1] - prev); prev = root[-1]
        hs.append(float(h[-1])); errs.append(d["ctx_err_cm"]); vols.extend(v.sum(1).tolist()); diag_all.append((wn, pts, h))
        assert np.isfinite(wn).all() and np.isfinite(pts).all(), "non-finite chain output"
    return {"steps": np.array(rootsx), "h": np.array(hs), "err": np.array(errs), "vols": np.array(vols), "clipped": clip_n, "d": diag_all, "sess": sess}


st = run_chain(0.0, 0.0, 6)
adv = np.linalg.norm(st["steps"][:, [0, 2]], axis=1)
check("chain straight: every chunk advances ~ the commanded 1.1 m", bool((np.abs(adv - DX) < 0.25).all()), f"{np.round(adv, 2).tolist()}")
check("chain straight: context carried over (model reproduces the previous frames within 5 cm, no drift growth)", st["err"].max() < 5 and st["err"][-1] < st["err"][1] + 2, f"{np.round(st['err'], 1).tolist()} cm")
check("chain straight: heading stays within 15 degrees of the start over 6 chunks", float(np.abs(np.degrees(st["h"]) - 90).max()) < 15, f"{np.round(np.degrees(st['h']), 0).tolist()}")
check("chain straight: body volume stable and non-empty", st["vols"].min() > 120 and st["vols"].max() < 320, f"{st['vols'].min()}-{st['vols'].max()} voxels")
check("chain straight: nothing clipped by the grid", st["clipped"] == 0, f"{st['clipped']} frames")
for yaw in (0.35, -0.35):
    t = run_chain(yaw, 0.0, 5)
    dh = np.degrees(np.diff(np.unwrap(np.concatenate([[np.pi / 2], t["h"]]))))
    check(f"chain yaw {yaw:+.2f} rad/chunk: heading turns ~{np.degrees(yaw):+.0f} deg per chunk in the commanded direction", bool(np.sign(dh).min() == np.sign(yaw) and np.sign(dh).max() == np.sign(yaw) and (np.abs(dh - np.degrees(yaw)) < 8).all()), f"{np.round(dh, 1).tolist()} deg")
    check(f"chain yaw {yaw:+.2f}: context carried over, nothing clipped", t["err"].max() < 5 and t["clipped"] == 0, f"err max {t['err'].max():.1f} cm, clipped {t['clipped']}")
    check(f"chain yaw {yaw:+.2f}: root path curves to the commanded side (left = -z)", np.sign(t["steps"][-1, 2]) == (-1 if yaw > 0 else 1), f"last step dz {t['steps'][-1, 2]:+.2f}")
wn, pts, h = st["d"][0]
h2 = heading(pts[:, JOINTS.index("RightLeg")], pts[:, JOINTS.index("LeftLeg")])
check("egocentric frame: the body faces +x in every frame whatever the world heading", float(np.abs(h2 - np.pi / 2).max()) < 1e-4, f"max dev {np.abs(h2 - np.pi / 2).max():.1e} rad")
t = run_chain(0.35, 0.0, 3)
vox_turn = np.concatenate([S.voxelize_ego(p, t["sess"]["y0"], "thin") for _, p, _ in t["d"]])
iou = [float((vox_turn[i] & vox_turn[i + 1]).sum() / max(1, (vox_turn[i] | vox_turn[i + 1]).sum())) for i in range(len(vox_turn) - 1)]
bnd = [iou[k] for k in (len(t["d"][0][0]) - 1, len(t["d"][0][0]) + len(t["d"][1][0]) - 1)]
check("egocentric voxels: no jump at chunk boundaries while turning (boundary IoU close to the typical frame-to-frame IoU)", min(bnd) > np.median(iou) - 0.15, f"boundary {np.round(bnd, 2).tolist()} vs median {np.median(iou):.2f}")

# --- HTTP layer (in-process server on an ephemeral port, never touches the running sidecar) ---
import base64  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402

srv = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(eng))
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"


def post(path, obj):
    req = urllib.request.Request(base + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


code, a = post("/chain/start", {"context": {"clip": "walk", "start": 40}, "fid": "thin"})
check("HTTP /chain/start returns a session and the 4 context frames", code == 200 and a["frames"] == 4 and len(base64.b64decode(a["data"])) == 4 * S.N ** 3 and len(a["root"]) == 4, f"{code} {a.get('frames')}")
sid = a["session"]
code, b = post("/chain/step", {"session": sid, "target": {"clip": "walk", "frame": 100, "dx": 1.1, "dz": 0, "yaw": 0.2}, "tokens": 8})
check("HTTP /chain/step returns 4*tokens-4 new frames, root path and diagnostics", code == 200 and b["frames"] == 28 and len(b["root"]) == 28 and b["clipped_frames"] == 0 and b["ctx_err_cm"] < 5, f"{code} frames {b.get('frames')} err {b.get('ctx_err_cm')}")
code, b2 = post("/chain/step", {"session": sid, "target": {"clip": "walk", "frame": 100, "dx": 1.1}, "tokens": 8})
check("HTTP second step continues from the first (root x advances past the previous end)", code == 200 and b2["root"][0][0] > b["root"][-1][0] - 0.2 and b2["steps"] == 2, f"{b['root'][-1][:3]} -> {b2['root'][0][:3]}")
for label, path, body, want in [
    ("unknown session -> 404", "/chain/step", {"session": "nope", "target": {"clip": "walk", "frame": 1}}, 404),
    ("bad target clip -> 400", "/chain/step", {"session": sid, "target": {"clip": "nope", "frame": 1}}, 400),
    ("bad target frame -> 400", "/chain/step", {"session": sid, "target": {"clip": "walk", "frame": 99999}}, 400),
    ("absurd offset -> 400", "/chain/step", {"session": sid, "target": {"clip": "walk", "frame": 1, "dx": 50}}, 400),
    ("bad tokens -> 400", "/chain/step", {"session": sid, "target": {"clip": "walk", "frame": 1}, "tokens": 2}, 400),
    ("bad start clip -> 400", "/chain/start", {"context": {"clip": "nope"}}, 400),
    ("bad start index -> 400", "/chain/start", {"context": {"clip": "walk", "start": -3}}, 400),
    ("bad fid -> 400", "/chain/start", {"context": {"clip": "walk"}, "fid": "huge"}, 400),
    ("missing target field -> 400 (not 404: KeyError is a LookupError)", "/chain/step", {"session": sid}, 400),
    ("missing context field -> 400", "/chain/start", {}, 400),
]:
    code, r = post(path, body)
    check("HTTP " + label, code == want and "error" in r, f"{code} {r.get('error', '')[:60]}")
code, r = post("/chain/end", {"session": sid})
code2, r2 = post("/chain/step", {"session": sid, "target": {"clip": "walk", "frame": 1}})
check("HTTP /chain/end drops the session", code == 200 and r["ended"] and code2 == 404)
for _ in range(S.MAX_CHAINS + 2):
    post("/chain/start", {"context": {"clip": "walk", "start": 0}})
check("session store is bounded (oldest dropped)", len(eng.chains) <= S.MAX_CHAINS, f"{len(eng.chains)} <= {S.MAX_CHAINS}")
# --- optional joints in the chain payload + behaviour clip aliases (hurdle_jump / duck) ---
code, a = post("/chain/start", {"context": {"clip": "walk", "start": 40}})
code, b = post("/chain/step", {"session": a["session"], "target": {"clip": "walk", "frame": 100, "dx": 1.1}, "tokens": 6, "joints": True})
check("chain step with joints:true returns world joints (frames x 30 x 3) and their names", code == 200 and np.array(b["joints"]).shape == (b["frames"], 30, 3) and b["joint_names"] == S.JOINTS and np.isfinite(np.array(b["joints"])).all(), f"{code} {np.array(b.get('joints', [])).shape}")
code, b = post("/chain/step", {"session": a["session"], "target": {"clip": "walk", "frame": 100, "dx": 1.1}, "tokens": 6})
check("chain step without joints stays lean (no joints key)", code == 200 and "joints" not in b)
for alias, stem in S.BEHAVIOUR_CLIPS.items():
    if alias in eng.clips:
        check(f"behaviour clip alias {alias!r} is a loaded clip with frames", eng.clips[alias]["frames"] > 20, f"{eng.clips[alias]['frames']} frames")
        code, b = post("/chain/step", {"session": a["session"], "target": {"clip": alias, "frame": 40, "dx": 1.2}, "tokens": 6})
        check(f"chain step towards {alias!r} works", code == 200 and b["frames"] == 20)
    else:
        print(f"SKIP behaviour clip {alias}: {stem} not on disk")
post("/chain/end", {"session": a["session"]})
# --- learned pose + motion model (ONNX); skipped visibly when no model has been exported to sidecar/learned ---
if eng.learned is None:
    print("SKIP learned-model tests: " + str(eng.learned_error))
else:
    with urllib.request.urlopen(base + "/health", timeout=30) as r:
        hl = json.loads(r.read())
    check("HTTP /health reports the learned model", hl.get("learned") and hl["learned"]["latent"] == eng.learned.L, str(hl.get("learned")))
    lreq = {"context": {"clip": "walk", "start": 60}, "target": {"clip": "sit_on_chair", "frame": 40, "dx": 0.6}, "tokens": 12}
    t0 = time.time()
    code, la = post("/learned", lreq)
    LT = 4 * 12
    lf = np.frombuffer(base64.b64decode(la["data"]), np.uint8).reshape(la["frames"], -1).astype(bool) if code == 200 else None
    check("HTTP /learned returns 4*tokens frames, root path, context kept", code == 200 and la["frames"] == LT and la["learned_from"] == 4 and len(la["root"]) == LT and lf.shape[1] == S.N ** 3
          and min(la["volumes"]) > 0 and np.isfinite(np.array(la["root"])).all(), f"{code} {la.get('frames')} frames, {la.get('gen_ms')} ms, volumes {min(la['volumes'])}-{max(la['volumes'])}")
    code, lb = post("/learned", lreq)
    check("learned generation is deterministic", code == 200 and lb["data"] == la["data"] and lb["root"] == la["root"])
    iou_rt = [float((lf[k] & g).sum() / max(1, (lf[k] | g).sum())) for k, g in enumerate(eng.learned.decode(eng.learned.encode(lf[:4].astype(np.uint8))))]
    check("pose AE round trip on the 4 context frames reproduces them (IoU > .7)", min(iou_rt) > 0.7, f"{np.round(iou_rt, 3).tolist()}")
    ids = lf[4:].reshape(len(lf) - 4, -1)
    check("learned frames after the context move (not frozen on the last context frame)", float((ids[-1] ^ lf[3]).sum()) > 20, f"{int((ids[-1] ^ lf[3]).sum())} voxels differ at the end")
    code, lc = post("/learned", {**lreq, "compare": True})
    cmp_ = lc.get("compare", {})
    check("compare=True reports IoU for every generated frame and root error vs MotionBricks", code == 200 and len(cmp_.get("iou", [])) == LT - 4 and 0 < cmp_["mean_iou"] <= 1 and cmp_["root_final_cm"] >= 0, str({k: v for k, v in cmp_.items() if k != "iou"}))
    print(f"INFO  learned walk->sit vs MotionBricks: mean IoU {cmp_.get('mean_iou')}, first/last frame IoU {cmp_['iou'][0]}/{cmp_['iou'][-1]}, request {1000 * (time.time() - t0):.0f} ms total")
    for label, body, want in [
        ("learned: fid chunky -> 400", {**lreq, "fid": "chunky"}, 400),
        ("learned: unknown context clip -> 400", {**lreq, "context": {"clip": "nope", "start": 0}}, 400),
        ("learned: bad start -> 400", {**lreq, "context": {"clip": "walk", "start": 99999}}, 400),
        ("learned: bad target frame -> 400", {**lreq, "target": {"clip": "walk", "frame": -1}}, 400),
        ("learned: tokens 3 -> 400", {**lreq, "tokens": 3}, 400),
        ("learned: absurd offset -> 400", {**lreq, "target": {"clip": "walk", "frame": 5, "dx": 99}}, 400),
        ("learned: missing target -> 400", {"context": {"clip": "walk", "start": 0}}, 400),
    ]:
        code, r = post("/learned", body)
        check("HTTP " + label, code == want and "error" in r, f"{code} {r.get('error', '')[:60]}")
    try:
        eng.learned.rollout(lf[:3], lf[3], np.zeros((3, 3)), np.zeros(3), 8)
        check("rollout rejects a context that is not 4 frames", False)
    except ValueError:
        check("rollout rejects a context that is not 4 frames", True)
    # --- learned v3 chained generation (turning); skipped visibly without motion_step3.onnx ---
    if eng.learned.step3 is None:
        print("SKIP learned v3 chain tests: no motion_step3.onnx in the model directory")
    else:
        code, s0 = post("/learned/chain/start", {"context": {"clip": "walk", "start": 40}, "fid": "thin"})
        check("HTTP /learned/chain/start returns a session, the 4 context frames and the learned backend tag", code == 200 and s0["frames"] == 4 and s0["backend"] == "learned" and "y0" in s0 and len(s0["root"]) == 4, f"{code} {s0.get('backend')}")
        lsid = s0["session"]
        yaw = 0.35
        hs, roots, vols = [s0["root"][-1][3]], [s0["root"][-1][:3]], []
        for _ in range(4):
            code, st = post("/learned/chain/step", {"session": lsid, "target": {"clip": "walk", "frame": 100, "dx": 1.1, "dz": 0, "yaw": yaw}, "tokens": 8})
            ok = code == 200 and st["frames"] == 28 and len(st["root"]) == 28 and st["backend"] == "learned" and np.isfinite(np.array(st["root"])).all()
            check("HTTP /learned/chain/step returns 4*tokens-4 frames with a finite root path", ok, f"{code} {st.get('error', st.get('frames'))}")
            if not ok:
                break
            hs.append(st["root"][-1][3]); roots.append(st["root"][-1][:3]); vols.append(min(st["volumes"]))
        else:
            dh = np.degrees(np.diff(np.unwrap(hs)))
            check(f"learned chain: heading turns left on a +{yaw} rad command, every chunk", bool((dh > 3).all()), f"{np.round(dh, 1).tolist()} deg per chunk (commanded {np.degrees(yaw):.0f})")
            check("learned chain: the body keeps advancing", float(np.linalg.norm(np.array(roots[-1])[[0, 2]] - np.array(roots[0])[[0, 2]])) > 1.5, f"{np.round(roots[-1], 2).tolist()}")
            check("learned chain: body never vanishes over 4 chunks", min(vols) > 60, f"min voxels {min(vols)}")
        code, r = post("/chain/step", {"session": lsid, "target": {"clip": "walk", "frame": 100, "dx": 1.0}})
        check("a learned session cannot be stepped through /chain/step", code == 400, f"{code} {r.get('error', '')[:60]}")
        code, mb0 = post("/chain/start", {"context": {"clip": "walk", "start": 40}})
        code, r = post("/learned/chain/step", {"session": mb0["session"], "target": {"clip": "walk", "frame": 100, "dx": 1.0}})
        check("a MotionBricks session cannot be stepped through /learned/chain/step", code == 400, f"{code} {r.get('error', '')[:60]}")
        code, r = post("/learned/chain/start", {"context": {"clip": "walk", "start": 40}, "fid": "chunky"})
        check("learned chain start rejects a non-thin body", code == 400, f"{code}")
        code, r = post("/learned/chain/end", {"session": lsid})
        check("HTTP /learned/chain/end drops the session", code == 200 and r["ended"])
srv.shutdown()

print("\nALL PASS" if not fails else f"\n{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)

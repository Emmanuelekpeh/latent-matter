"""Chained MotionBricks data with YAW targets (the learned model's turning + chaining training set), generated IN-PROCESS with the sidecar's Engine
(exactly the code path /chain/start + /chain/step use, so the data is what the arena gets).
Every chunk = one stream: 4 context frames (chunk 0 = true clip frames, later chunks = the previous chunk's last 4 frames) + the emitted frames, all as
egocentric voxels in the session grid (one vertical offset y0 per chain), the world root path (x,y,z,heading) of every frame, the placed goal pose voxels +
root + heading, and the command (target clip/frame, dx, dz, yaw, tokens). Chains mix  arena-like walking commands (walk clip, yaw +-0.7, the arena's dx/dz),
free random targets (any clip, yaw +-0.9) and, with --recipes, scripted jump / duck sequences (found by behaviour_search.py).
    .cpu-venv\\Scripts\\python.exe gen_chain_data.py --worker 0 --workers 2 --chains 800 [--recipes recipes.json] [--out chain_data]
Writes <out>/part{worker}.npz + .json, saved every 25 chains (resumable: an existing part is continued, its chains are not redone)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--chains", type=int, default=800, help="chains for THIS worker")
ap.add_argument("--chunks", type=int, default=4, help="random chunks per ordinary chain")
ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--recipes", default=None, help="json {'jump': [steps], 'duck': [steps]}; a step = [clip, frame, dx, dz, yaw, tokens]")
ap.add_argument("--behaviour-share", type=float, default=0.2, help="share of chains that are scripted jump / duck sequences (needs --recipes)")
ap.add_argument("--out", default="chain_data")
a = ap.parse_args()
OUT = HERE / a.out
OUT.mkdir(exist_ok=True)
eng = S.Engine(a.threads, all_clips=True, learned_dir=str(HERE / "no_learned_here"))
names = sorted(eng.clips)
WALKS = [n for n in names if any(k in n.lower() for k in ("walk", "jog", "run_loop"))]
WALK = "Neutral_walk_forward_002__A057"
IDLE = "idle_loop_001__A268"
recipes = json.loads(Path(a.recipes).read_text()) if a.recipes else {}
rng = np.random.default_rng(31000 + a.worker)
part = OUT / f"part{a.worker}"
chunks = []  # per chunk: dict(bits, root, goal_bits, goal, meta)
if part.with_suffix(".npz").exists():  # resume
    z, m = np.load(part.with_suffix(".npz")), json.loads(part.with_suffix(".json").read_text())
    off = 0
    for md in m["chunks"]:
        T = md["frames"]
        chunks.append(dict(bits=z["bits"][off:off + T], root=z["root"][off:off + T], goal_bits=z["goal_bits"][len(chunks)], goal=z["goal"][len(chunks)], meta=md))
        off += T
    print(f"worker {a.worker}: resuming from {len(chunks)} chunks", flush=True)
done_chains = max([c["meta"]["chain"] - a.worker * 1_000_000 for c in chunks], default=-1) + 1


def save():
    np.savez(part.with_suffix(".npz"), bits=np.concatenate([c["bits"] for c in chunks]), root=np.concatenate([c["root"] for c in chunks]).astype(np.float32),
             goal_bits=np.stack([c["goal_bits"] for c in chunks]), goal=np.stack([c["goal"] for c in chunks]).astype(np.float32))
    part.with_suffix(".json").write_text(json.dumps({"worker": a.worker, "chunks": [c["meta"] for c in chunks]}))


def arena_step():
    """What the arena commands while walking: walk clip, yaw within +-0.7, the planner's dx/dz arc."""
    yaw = float(np.clip(rng.normal(0, 0.35), -0.7, 0.7))
    clip = WALK if rng.random() < 0.7 else WALKS[int(rng.integers(len(WALKS)))]
    return [clip, int(rng.integers(0, eng.clips[clip]["frames"])), 1.1 * np.cos(yaw / 2), -1.1 * np.sin(yaw / 2), yaw, int(rng.choice([6, 8, 8, 10]))]


def free_step():
    clip = names[int(rng.integers(len(names)))]
    yaw = float(rng.uniform(-0.9, 0.9))
    return [clip, int(rng.integers(0, eng.clips[clip]["frames"])), float(rng.uniform(0, 2.2)), float(rng.uniform(-.5, .5)), yaw, int(rng.choice([6, 8, 10, 12, 14]))]


def stop_step():
    return [IDLE, int(rng.integers(0, eng.clips[IDLE]["frames"])), float(rng.uniform(0.0, 0.8)), float(rng.uniform(-.3, .3)), float(rng.uniform(-.5, .5)), 6]


def plan(kind):
    if kind in ("jump", "duck"):
        r = recipes[kind][int(rng.integers(len(recipes[kind])))]
        walk_in = [arena_step(), arena_step()]
        if rng.random() < 0.5:  # a shortened approach stride (what the arena commands to land inside the behaviour window)
            s = arena_step(); k = float(rng.uniform(0.55, 1.0)); s[2] *= k; s[3] *= k
            walk_in.append(s)
        return walk_in + [list(s) for s in r] + [arena_step()]
    mode = rng.random()
    steps = [arena_step() if rng.random() < 0.7 else free_step()]  # chunk 0 may start from any clip pose, so also some free steps
    for _ in range(a.chunks - 1):
        steps.append(arena_step() if mode < 0.55 else (free_step() if mode < 0.85 else stop_step()))
    return steps


def run_chain(ci, kind):
    cclip = names[int(rng.integers(len(names)))] if kind == "random" and rng.random() < 0.5 else WALKS[int(rng.integers(len(WALKS)))]
    start = int(rng.integers(0, eng.clips[cclip]["frames"] - 4))
    sess, w0 = eng.chain_start(cclip, start, "thin")
    enc, new = sess["enc"], []
    for k, (clip, frame, dx, dz, yaw, tokens) in enumerate(plan(kind)):
        ctx_w = sess["ctx"].copy()
        tgt = eng.place_target(enc, ctx_w[3], clip, int(frame), float(dx), float(dz), float(yaw))[None]
        try:
            emit, diag = eng.chain_step(sess, clip, int(frame), int(tokens), float(dx), float(dz), float(yaw))
        except Exception as e:  # logged, the chain ends here (never fabricated)
            print(f"chain {ci} chunk {k} failed ({type(e).__name__}: {e}); chain stops", flush=True)
            break
        w = np.concatenate([ctx_w, emit])
        pts, h, root = S.egocentric_points(enc, w)
        vox = S.voxelize_ego(pts, sess["y0"], "thin")
        gp, gh, groot = S.egocentric_points(enc, tgt)
        gvox = S.voxelize_ego(gp, sess["y0"], "thin")
        new.append(dict(bits=np.packbits(vox, axis=1), root=np.concatenate([root, h[:, None]], 1), goal_bits=np.packbits(gvox[0]), goal=np.concatenate([groot[0], gh[:1]]),
                        meta=dict(chain=ci, k=k, kind=kind, ctx_clip=cclip, ctx_start=start, tgt=clip, frame=int(frame), dx=round(float(dx), 3), dz=round(float(dz), 3), yaw=round(float(yaw), 3),
                                  tokens=int(tokens), frames=int(len(w)), ctx_err_cm=round(diag["ctx_err_cm"], 2))))
    return new


t0 = time.time()
n0 = len(chunks)
for ci in range(done_chains, done_chains + a.chains):
    gid = a.worker * 1_000_000 + ci
    kind = "random"
    if recipes and rng.random() < a.behaviour_share:
        kind = ("jump", "duck")[int(rng.integers(2))] if all(k in recipes for k in ("jump", "duck")) else next(iter(recipes))
    chunks += run_chain(gid, kind)
    if (ci - done_chains + 1) % 25 == 0:
        save()
        print(f"worker {a.worker}: {ci - done_chains + 1}/{a.chains} chains, {len(chunks)} chunks, {time.time() - t0:.0f}s", flush=True)
save()
print(f"worker {a.worker} DONE: {len(chunks) - n0} new chunks ({len(chunks)} total), {sum(c['meta']['frames'] for c in chunks)} frames, {time.time() - t0:.0f}s", flush=True)


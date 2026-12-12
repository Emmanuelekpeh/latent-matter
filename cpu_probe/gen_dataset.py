"""Generate a real MotionBricks voxel-pose dataset through the running sidecar (all 16 context->target clip pairs, random starts/targets).
Writes dataset/frames.npy (uint8 [F, 28^3], z-major, thin body) and dataset/meta.json (per-stream and per-frame labels). No synthetic data."""
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "dataset"
OUT.mkdir(exist_ok=True)
CLIPS = {"walk": 272, "jump_over_obstacle": 150, "sit_on_chair": 137, "idle": 285}
PER_PAIR = int(sys.argv[1]) if len(sys.argv) > 1 else 14
rng = np.random.default_rng(2026)
frames, meta_f, streams = [], [], []
t0 = time.time()
sid = 0
for ctx in CLIPS:
    for tgt in CLIPS:
        for _ in range(PER_PAIR):
            req = {"context": {"clip": ctx, "start": int(rng.integers(0, CLIPS[ctx] - 4))},
                   "target": {"clip": tgt, "frame": int(rng.integers(0, CLIPS[tgt])), "dx": round(float(rng.uniform(0, 2.0)), 2), "dz": round(float(rng.uniform(-.4, .4)), 2)},
                   "tokens": int(rng.choice([8, 10, 12, 14])), "fid": "thin"}
            r = urllib.request.Request("http://127.0.0.1:8766/generate", json.dumps(req).encode(), {"Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(r, timeout=120).read())
            v = np.frombuffer(base64.b64decode(d["data"]), np.uint8).reshape(d["frames"], -1)
            frames.append(v)
            streams.append({"stream": sid, "ctx": ctx, "tgt": tgt, "req": req, "frames": d["frames"]})
            meta_f += [{"stream": sid, "t": t} for t in range(d["frames"])]
            sid += 1
    print(f"ctx {ctx} done: {sid} streams, {sum(len(f) for f in frames)} frames, {time.time() - t0:.0f}s", flush=True)
arr = np.concatenate(frames)
np.save(OUT / "frames.npy", arr)
(OUT / "meta.json").write_text(json.dumps({"streams": streams, "frames": meta_f, "N": 28}))
print("saved", arr.shape, "streams", sid, f"{time.time() - t0:.0f}s")

"""Large real MotionBricks voxel-pose dataset over ALL 38 SOMA clips (sidecar started with --all-clips, port 8767).
Random (context clip, target clip) pairs, random start/target frames/offset/length. Frames are stored bit-packed (np.packbits, 2744 B each).
    python gen_dataset2.py --worker 0 --workers 2 --streams 450
Writes dataset2/part{worker}.npz {bits [F,2744] uint8, stream [F], t [F]} and dataset2/part{worker}.json (per-stream labels). Saves every 50 streams."""
import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--streams", type=int, default=450, help="streams for THIS worker")
ap.add_argument("--port", type=int, default=8767)
a = ap.parse_args()
OUT = Path(__file__).resolve().parent / "dataset2"
OUT.mkdir(exist_ok=True)
base = f"http://127.0.0.1:{a.port}"
health = json.loads(urllib.request.urlopen(base + "/health", timeout=30).read())
clips = sorted(health["clips"])
frames_of = health["clips"]
print(f"worker {a.worker}/{a.workers}: {len(clips)} clips, skipped {health['skipped']}", flush=True)
rng = np.random.default_rng(9000 + a.worker)
bits, sid_l, t_l, streams = [], [], [], []


def save():
    np.savez(OUT / f"part{a.worker}.npz", bits=np.concatenate(bits), stream=np.array(sid_l, np.int32), t=np.array(t_l, np.int16))
    (OUT / f"part{a.worker}.json").write_text(json.dumps({"worker": a.worker, "clips": clips, "streams": streams}))


t0 = time.time()
for i in range(a.streams):
    ctx, tgt = clips[int(rng.integers(len(clips)))], clips[int(rng.integers(len(clips)))]
    req = {"context": {"clip": ctx, "start": int(rng.integers(0, frames_of[ctx] - 4))},
           "target": {"clip": tgt, "frame": int(rng.integers(0, frames_of[tgt])), "dx": round(float(rng.uniform(0, 2.2)), 2), "dz": round(float(rng.uniform(-.5, .5)), 2)},
           "tokens": int(rng.choice([8, 10, 12, 14, 16])), "fid": "thin"}
    r = urllib.request.Request(base + "/generate", json.dumps(req).encode(), {"Content-Type": "application/json"})
    try:
        d = json.loads(urllib.request.urlopen(r, timeout=180).read())
    except Exception as e:  # a failed request is logged and skipped, never fabricated
        print("request failed, skipped:", req, e, flush=True)
        continue
    v = np.frombuffer(base64.b64decode(d["data"]), np.uint8).reshape(d["frames"], -1)
    sid = a.worker * 100000 + len(streams)
    bits.append(np.packbits(v, axis=1))
    sid_l += [sid] * d["frames"]
    t_l += list(range(d["frames"]))
    streams.append({"stream": sid, "ctx": ctx, "tgt": tgt, "req": req, "frames": d["frames"]})
    if (len(streams)) % 50 == 0:
        save()
        print(f"worker {a.worker}: {len(streams)} streams, {len(t_l)} frames, {time.time() - t0:.0f}s", flush=True)
save()
print(f"worker {a.worker} DONE: {len(streams)} streams, {len(t_l)} frames, {time.time() - t0:.0f}s", flush=True)

"""Recover the ROOT path of every dataset2 stream by replaying its stored request through the sidecar Engine (the ONNX model is deterministic).
dataset2 was generated through /generate, which discards the root; the voxel frames are centred on it (treadmill frame), so root travel was lost.
Writes dataset2/roots.npz {root [F,3] (x,y,z in the context-aligned frame, metres), stream [F], t [F]} in the same frame order as part*.npz
(parts sorted by name, streams in file order). Verifies the replay: the re-voxelized frames must equal the stored bits (first --verify streams of each part).
    .cpu-venv\\Scripts\\python.exe gen_roots.py [--threads 4] [--verify 6]"""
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
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--verify", type=int, default=6)
a = ap.parse_args()

eng = S.Engine(a.threads, all_clips=True)
print(f"engine: {len(eng.clips)} clips, skipped {len(eng.skipped)}", flush=True)
roots, sid_l, t_l = [], [], []
t0 = time.time()
bad = 0
for p in sorted((HERE / "dataset2").glob("part*.npz")):
    z = np.load(p)
    meta = json.loads(p.with_suffix(".json").read_text())
    bits, stream = z["bits"], z["stream"]
    first = {}
    for i, s in enumerate(stream):
        first.setdefault(int(s), i)
    for k, s in enumerate(meta["streams"]):
        req = s["req"]
        root, P, _ = eng.generate(req["context"]["clip"], req["context"]["start"], req["target"]["clip"], req["target"]["frame"], req["tokens"],
                                  req["target"]["dx"], req["target"]["dz"])
        T = s["frames"]
        if len(root) != T or first[s["stream"]] + T > len(stream) or not (stream[first[s["stream"]]:first[s["stream"]] + T] == s["stream"]).all():
            raise RuntimeError(f"stream {s['stream']}: frame count / order mismatch ({len(root)} vs {T})")
        if k < a.verify:
            vox = S.voxelize_sequence(root, P, "thin")
            ref = np.unpackbits(bits[first[s["stream"]]:first[s["stream"]] + T], axis=1)[:, :vox.shape[1]]
            same = float((vox == ref).mean())
            bad += int(same < 1.0)
            print(f"verify {p.name} stream {s['stream']}: voxels identical fraction {same:.6f}", flush=True)
        roots.append(root.astype(np.float32)); sid_l += [s["stream"]] * T; t_l += list(range(T))
        if (k + 1) % 100 == 0:
            print(f"{p.name}: {k + 1} streams, {time.time() - t0:.0f}s", flush=True)
np.savez(HERE / "dataset2" / "roots.npz", root=np.concatenate(roots), stream=np.array(sid_l, np.int32), t=np.array(t_l, np.int16))
print(f"saved roots.npz ({len(sid_l)} frames) in {time.time() - t0:.0f}s; replay mismatches among verified streams: {bad}", flush=True)

"""End-to-end check of the SIDECAR learned pipeline (ONNX, voxelized from clip poses, no torch) on dataset2 held-out streams, against real MotionBricks output.
Each stream's stored request is replayed through Engine.learned_generate(compare=True). Compare the numbers with eval_motion.py (torch, dataset voxels):
they should agree closely; a gap means the sidecar voxelization / goal placement differs from the training data.
    .cpu-venv\\Scripts\\python.exe learned_check.py [--dir <learned onnx dir>] [--cap 60] [--threads 4]"""
import argparse
import sys
import time

import numpy as np

sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import lm_data as D  # noqa: E402
import mb_sidecar as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=None)
ap.add_argument("--cap", type=int, default=60)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

eng = S.Engine(a.threads, all_clips=True, learned_dir=a.dir)
if eng.learned is None:
    raise SystemExit("learned model not loaded: " + str(eng.learned_error))
bits, stream, t_all, streams, first, clips = D.load()
sp = D.splits(streams, clips)
rng = np.random.default_rng(a.seed)
val = sorted(sp["val"]); unseen = sorted(sp["unseen"]); rng.shuffle(unseen)
print(f"learned model steps trained: {eng.learned.meta.get('motion_steps_trained')}", flush=True)
for name, ids in [("held-out streams", val), ("UNSEEN clips", unseen)]:
    ious, ade, fin, ms = [], [], [], []
    t0 = time.time()
    for sid in ids[: a.cap]:
        req = streams[sid]["req"]
        r = eng.learned_generate(req["context"]["clip"], req["context"]["start"], req["target"]["clip"], req["target"]["frame"], req["tokens"], req["target"]["dx"], req["target"]["dz"], True)
        c = r["compare"]
        ious += c["iou"]; ade.append(c["root_ade_cm"]); fin.append(c["root_final_cm"]); ms.append(r["gen_ms"])
    v = np.array(ious)
    print(f"[{name}] {min(a.cap, len(ids))} streams, {len(v)} frames after the context: IoU vs MotionBricks mean {v.mean():.3f} p10 {np.percentile(v, 10):.3f} | root ADE {np.mean(ade):.1f} cm, "
          f"final {np.mean(fin):.1f} cm | learned rollout {np.mean(ms):.0f} ms/stream | {time.time() - t0:.0f}s", flush=True)

"""Can a chained crouch-walk target get the body clearly lower than the bend-down recipe? For each crouch clip / frame: walk-in x2, then K crouch chunks, then walk.
Prints, over 4 walking phases, the worst (highest) top-of-body height (max joint y + radius) reached DURING the last crouch chunk and the lowest ever (standing is ~1.77 m).
    .cpu-venv\\Scripts\\python.exe crouch_probe.py"""
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S  # noqa: E402

eng = S.Engine(4, all_clips=True, learned_dir=r"C:\nonexistent")
J = S.J
WALK = "Neutral_walk_forward_002__A057"
RAD = np.full(30, 0.05, np.float32); RAD[J["Head"]] = 0.10
CROUCH = ["crouch_ff_loop_180_R_001__A196", "crouch_ff_loop_270_R_002__A196", "crouch_ff_loop_360_R_001__A196"]


def run(clip, frame, k, start, D, tokens):
    sess, _ = eng.chain_start(WALK, start, "thin")
    enc = sess["enc"]; tops = []
    seq = [(WALK, 100, 1.1, 8)] * 2 + [(clip, frame, D, tokens)] * k + [(WALK, 100, 1.1, 6)]
    for c, f, dx, tk in seq:
        w, _ = eng.chain_step(sess, c, f, tk, dx, 0.0, 0.0)
        tops.append((w[:, enc.m2p, 1] + RAD).max(1))
    return tops


print("clip frame K D tokens | top-of-body height m: mean over phases of the LAST crouch chunk's minimum / worst phase | highest during last crouch chunk (worst phase)", flush=True)
for clip in CROUCH:
    n = eng.clips[clip]["frames"]
    for frame in (n // 6, n // 3, n // 2):
        for k, D, tk in ((1, 1.0, 8), (2, 1.0, 8)):
            rs = [run(clip, frame, k, s, D, tk) for s in (20, 50, 80, 110)]
            last = [r[2 + k - 1] for r in rs]
            print(f"{clip[:30]:30s} {frame:4d} K{k} D{D} t{tk} | min {np.mean([l.min() for l in last]):.2f} / {max(l.min() for l in last):.2f} | max during chunk {max(l.max() for l in last):.2f}", flush=True)

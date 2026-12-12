"""Search chained-target recipes that make MotionBricks jump over a hurdle / duck under a bar, robustly (4 different walking phases).
Recipe = list of chain steps after 2 walk-in chunks. Hurdle: height h, half thickness T; bar: bottom C, half thickness T. The obstacle is placed at the best offset
from the commanded apex/bend target (the placement rule is part of the result). Margin: lowest joint inside the footprint above the hurdle top (jump) / highest joint
below the bar bottom (duck), joint radius 0.05 (head 0.10). Prints the best recipes with the WORST margin over the walking phases (robust, not lucky).
    .cpu-venv\\Scripts\\python.exe behaviour_search.py [--T 0.05]"""
import argparse
import itertools
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=float, default=0.05)
a = ap.parse_args()
eng = S.Engine(6, all_clips=True, learned_dir=r"C:\nonexistent")
J = S.J
WALK = "Neutral_walk_forward_002__A057"
RAD = np.full(30, 0.05, np.float32); RAD[J["Head"]] = 0.10
STARTS = (20, 40, 60, 90)
OFFS = np.arange(-0.4, 0.46, 0.05)


def run(steps, start):
    sess, _ = eng.chain_start(WALK, start, "thin")
    enc = sess["enc"]; out = []
    for clip, frame, dx, tokens in [(WALK, 100, 1.1, 8), (WALK, 100, 1.1, 8)] + steps:
        w, d = eng.chain_step(sess, clip, frame, tokens, dx, 0.0, 0.0)
        out.append(w[:, enc.m2p, :3])
    return np.concatenate(out)


def margin(p, xh, kind, lim):
    x, y = p[..., 0], p[..., 1]
    ins = np.abs(x - xh) < a.T + RAD
    if not ins.any():
        return -9.0
    return float((y - RAD - lim)[ins].min()) if kind == "hurdle" else float((lim - (y + RAD))[ins].min())


def robust(steps, kind, lim, D):
    """worst margin over the walking phases at the offset (relative to the first non-walk target) that maximises that worst margin."""
    ps = [run(steps, s) for s in STARTS]
    best = (-9, 0)
    for o in OFFS:
        m = min(margin(p, p[2 * 28 - 1, 0, 0] + D + o, kind, lim) for p in ps)
        best = max(best, (m, float(o)))
    return best


print(f"hurdle half thickness {a.T}")
cands = []
for key, clip, apex, h in [("0.5b", "jump_over_obstacle_0_5m_R_002__A437", 65, 0.5), ("0.5", "jump_over_obstacle_0_5m_R_001__A415", 98, 0.5), ("0.75nh", "jump_over_obstacle_no_hand_0_75m_R_103__A416", 61, 0.75)]:
    for D, ta, d_apex in itertools.product((1.0, 1.4, 1.8), (6, 8), (0, -4)):
        for land_d, land_dx in itertools.product((10, 18), (0.9, 1.4)):
            steps = [(clip, apex + d_apex, D, ta), (clip, apex + land_d, land_dx, 6), (WALK, 100, 1.1, 6)]
            m, o = robust(steps, "hurdle", h, D)
            cands.append((m, o, key, D, ta, d_apex, land_d, land_dx, h))
cands.sort(reverse=True)
print("JUMP best recipes (worst-case margin m over 4 walking phases, hurdle offset o from the apex target):")
for c in cands[:8]:
    print(f"  m {c[0]:+.2f} o {c[1]:+.2f} | clip {c[2]} h={c[8]} apex D={c[3]} tokens {c[4]} apex-frame shift {c[5]} | landing frame +{c[6]} dx {c[7]}")
dcands = []
for key, clip, f0 in [("walk", "neutral_avoid_obstacle_bend_down_walk_ff_180_R_001__A543", 78), ("jog", "neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544", 66)]:
    for D, tk, shift, post in itertools.product((0.6, 1.0, 1.4), (6, 8, 10), (-6, 0, 6), (0, 1)):
        steps = [(clip, f0 + shift, D, tk)] + ([(clip, f0 + shift + 20, 0.9, 6)] if post else []) + [(WALK, 100, 1.1, 6)]
        m, o = robust(steps, "bar", 1.25, D)
        dcands.append((m, o, key, D, tk, shift, post))
dcands.sort(reverse=True)
print("DUCK best recipes (bar bottom 1.25 m):")
for c in dcands[:8]:
    print(f"  m {c[0]:+.2f} o {c[1]:+.2f} | clip {c[2]} bend D={c[3]} tokens {c[4]} frame shift {c[5]} extra recovery step {c[6]}")

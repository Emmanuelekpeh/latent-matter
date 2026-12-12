"""Can chained MotionBricks targets realise a jump over / a duck under an obstacle at a chosen place?
Walk in (2 chunks), target the jump apex pose (or the bend-down pose) D ahead, then a landing / walk target. For a hurdle (height h, half thickness T) at x_h the
body is clear when EVERY joint (radius r) whose x lies within the footprint is above h; for an overhead bar (bottom C) when every such joint is below C.
x_h is scanned relative to the commanded target so the placement rule and the margin are measured, not assumed.
    .cpu-venv\\Scripts\\python.exe chain_behaviour_probe.py"""
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S  # noqa: E402

eng = S.Engine(6, all_clips=True, learned_dir=r"C:\nonexistent")
J = S.J
WALK = "Neutral_walk_forward_002__A057"
JUMPS = {"0.5": ("jump_over_obstacle_0_5m_R_001__A415", 98, 0.5), "0.5b": ("jump_over_obstacle_0_5m_R_002__A437", 65, 0.5), "0.75": ("jump_over_obstacle_0_75m_R_103__A416", 74, 0.75)}
DUCKS = {"walk": ("neutral_avoid_obstacle_bend_down_walk_ff_180_R_001__A543", 78), "jog": ("neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544", 66)}
T = 0.15
RAD = np.full(30, 0.06, np.float32)
RAD[J["Head"]] = 0.10


def run(steps, start=40):
    sess, _ = eng.chain_start(WALK, start, "thin")
    enc = sess["enc"]; out = []
    for clip, frame, dx, tokens in steps:
        w, d = eng.chain_step(sess, clip, frame, tokens, dx, 0.0, 0.0)
        out.append(w[:, enc.m2p, :3])
    return np.concatenate(out)


def hurdle_margin(p, xh, h):
    """min over frames and joints inside the footprint of (y - r - h); positive = clear. +inf when nothing is inside."""
    x, y = p[..., 0], p[..., 1] - RAD
    ins = np.abs(x - xh) < T + RAD
    return float((y - h)[ins].min()) if ins.any() else np.inf


def bar_margin(p, xh, c):
    x, y = p[..., 0], p[..., 1] + RAD
    ins = np.abs(x - xh) < T + RAD
    return float((c - y)[ins].min()) if ins.any() else np.inf


walk = [(WALK, 100, 1.1, 8), (WALK, 100, 1.1, 8)]
print("JUMPS (margin = lowest joint above the hurdle top, metres; >0 clear)")
for key, (clip, fr, h) in JUMPS.items():
    for D in (1.0, 1.6):
        for land in (fr + 12, fr + 20):
            p = run(walk + [(clip, fr, D, 6), (clip, land, 0.9, 6), (WALK, 100, 1.1, 8)])
            base = p[2 * 28 - 1, 0, 0]
            best = max(((hurdle_margin(p, base + D + o, h), o) for o in np.arange(-0.3, 0.45, 0.05)), key=lambda t: t[0])
            ok = [round(float(o), 2) for o in np.arange(-0.3, 0.45, 0.05) if hurdle_margin(p, base + D + o, h) > 0.03]
            print(f"  {key} (h={h}) apex D={D} landing frame {land}: best hurdle offset {best[1]:+.2f} m from the target -> margin {best[0]:+.2f} m; offsets with >3 cm margin: {ok}; max |z| {np.abs(p[:, 0, 2]).max():.2f}")
print("DUCKS (margin = highest body point below the bar bottom C=1.25, metres; >0 clear)")
for key, (clip, fr) in DUCKS.items():
    for D in (0.8, 1.2):
        p = run(walk + [(clip, fr, D, 8), (WALK, 100, 1.1, 8)])
        base = p[2 * 28 - 1, 0, 0]
        for c in (1.25,):
            res = [(bar_margin(p, base + D + o, c), o) for o in np.arange(-0.4, 0.45, 0.05)]
            best = max(res, key=lambda t: t[0])
            ok = [round(float(o), 2) for m, o in res if m > 0.03]
            print(f"  {key} D={D} C={c}: best bar offset {best[1]:+.2f} -> margin {best[0]:+.2f} m; offsets with >3 cm margin: {ok}")
        std = bar_margin(run(walk + [(WALK, 100, 1.1, 8), (WALK, 100, 1.1, 8)]), base + D, 1.25)
        print(f"     control (just walking through the same bar): margin {std:+.2f} m (negative = hits)")

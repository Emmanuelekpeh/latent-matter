"""Second robustness pass for the behaviour recipes: (a) CONTROLS - plain walking through the obstacle must collide (else the test measures nothing);
(b) the jump recipe at several apex distances D and the duck recipe (bend) at several D / bar heights: for each obstacle offset u (metres from the root at the start of
the behaviour chunk) the worst margin over 8 walking phases x 3 walk-in yaws. Margin sign convention as in recipe_check.py (>0 = clears; joint radius 0.05, head 0.10).
Also prints the ground level (lowest joint) of the chain frame, which the page needs to draw hurdle heights.
    .cpu-venv\\Scripts\\python.exe recipe_check2.py"""
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S  # noqa: E402

eng = S.Engine(4, all_clips=True, learned_dir=r"C:\nonexistent")
J = S.J
WALK = "Neutral_walk_forward_002__A057"
RAD = np.full(30, 0.05, np.float32); RAD[J["Head"]] = 0.10
T = 0.05
STARTS = (10, 25, 40, 55, 70, 90, 110, 130)
YAWS = (-0.2, 0.0, 0.2)
JUMP75 = "jump_over_obstacle_no_hand_0_75m_R_103__A416"
BEND = "neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544"
U = np.arange(1.3, 2.31, 0.1)


def run(steps, start, walk_yaw):
    sess, _ = eng.chain_start(WALK, start, "thin")
    enc = sess["enc"]; out = []; x0 = None
    walk = (WALK, 100, 1.1 * np.cos(walk_yaw / 2), -1.1 * np.sin(walk_yaw / 2), walk_yaw, 8)
    for i, (clip, frame, dx, dz, yaw, tokens) in enumerate([walk, walk] + steps):
        if i == 2:
            x0 = sess["ctx"][3][enc.m2p[0], :3].copy()
        w, _ = eng.chain_step(sess, clip, frame, tokens, dx, dz, yaw)
        out.append(w[:, enc.m2p, :3])
    return np.concatenate(out), x0


def margin(p, xh, kind, lim):
    ins = np.abs(p[..., 0] - xh) < T + RAD
    if not ins.any():
        return np.nan
    y = p[..., 1]
    return float((y - RAD - lim)[ins].min()) if kind == "hurdle" else float((lim - (y + RAD))[ins].min())


def table(title, steps, kind, lims):
    runs = [run(steps, s, wy) for s in STARTS for wy in YAWS]
    print(f"== {title}: {len(runs)} runs", flush=True)
    for lim in lims:
        row = []
        for u in U:
            ms = [margin(p, x0[0] + u, kind, lim) for p, x0 in runs]
            ok = [m for m in ms if not np.isnan(m)]
            row.append(f"{min(ok):+.2f}" if len(ok) == len(ms) else "  n/a")
        print(f"  {kind} {lim:.2f}  worst margin at u = " + " ".join(f"{u:.1f}" for u in U), flush=True)
        print("                      " + "      " + " ".join(row), flush=True)
    return runs


walk = [(WALK, 100, 1.1, 0, 0, 6)] * 3
runs = [run(walk, s, 0.0) for s in STARTS]
print(f"ground level of the chain frame: lowest joint (centre) {min(p[..., 1].min() for p, _ in runs):.3f} m, highest standing joint centre {max(p[..., 1].max() for p, _ in runs):.3f} m", flush=True)
for kind, lim in (("hurdle", 0.5), ("hurdle", 0.75), ("bar", 1.45)):
    ms = [min(margin(p, x0[0] + u, kind, lim) for u in U if not np.isnan(margin(p, x0[0] + u, kind, lim))) for p, x0 in runs]
    print(f"CONTROL plain walking vs {kind} {lim}: worst margin over phases and offsets {min(ms):+.2f} (must be negative)", flush=True)
for D in (1.2, 1.4, 1.6, 1.8):
    table(f"jump D={D}", [(JUMP75, 61, D, 0, 0, 6), (JUMP75, 71, 1.4, 0, 0, 6), (WALK, 100, 1.1, 0, 0, 6)], "hurdle", (0.5, 0.75))
for D in (1.0, 1.4, 1.7):
    table(f"duck D={D}", [(BEND, 66, D, 0, 0, 8), (WALK, 100, 1.1, 0, 0, 6)], "bar", (1.35, 1.45, 1.55))

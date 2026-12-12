"""Robustness of the behaviour recipes found by behaviour_search.py: margin vs obstacle offset over 8 walking phases x 3 walk-in yaw settings.
Margin = lowest joint inside the footprint above the hurdle top (jump) / highest joint below the bar bottom (duck), joint radius 0.05 (head 0.10).
The obstacle is a WIDE wall perpendicular to the approach; its x position is measured from the root at the START of the first behaviour chunk (= the end of the walk-in).
    .cpu-venv\\Scripts\\python.exe recipe_check.py"""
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
JUMP5 = "jump_over_obstacle_0_5m_R_001__A415"; JUMP75 = "jump_over_obstacle_no_hand_0_75m_R_103__A416"
BEND = "neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A544"
RECIPES = {
    "jump 0.75": ("hurdle", 0.75, [(JUMP75, 61, 1.8, 0, 0, 6), (JUMP75, 71, 1.4, 0, 0, 6), (WALK, 100, 1.1, 0, 0, 6)]),
    "jump 0.5": ("hurdle", 0.5, [(JUMP5, 94, 1.8, 0, 0, 6), (JUMP5, 108, 1.4, 0, 0, 6), (WALK, 100, 1.1, 0, 0, 6)]),
    "duck 1.25": ("bar", 1.25, [(BEND, 66, 1.4, 0, 0, 8), (WALK, 100, 1.1, 0, 0, 6)]),
}


def run(steps, start, walk_yaw):
    sess, _ = eng.chain_start(WALK, start, "thin")
    enc = sess["enc"]; out = []; x0 = None
    for i, (clip, frame, dx, dz, yaw, tokens) in enumerate([(WALK, 100, 1.1 * np.cos(walk_yaw / 2), -1.1 * np.sin(walk_yaw / 2), walk_yaw, 8)] * 2 + steps):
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


for name, (kind, lim, steps) in RECIPES.items():
    runs = [run(steps, s, wy) for s in STARTS for wy in (-0.2, 0.0, 0.2)]
    print(f"== {name}: {len(runs)} runs; obstacle offset from the root at the start of the behaviour chunk (m): worst / mean margin (m), runs that never reach the obstacle", flush=True)
    for off in np.arange(1.2, 2.81, 0.1):
        ms = [margin(p, x0[0] + off, kind, lim) for p, x0 in runs]
        bad = sum(np.isnan(ms))
        ok = [m for m in ms if not np.isnan(m)]
        print(f"  {off:.1f}  worst {min(ok) if ok else float('nan'):+.2f} mean {np.mean(ok) if ok else float('nan'):+.2f}  unreached {bad}", flush=True)

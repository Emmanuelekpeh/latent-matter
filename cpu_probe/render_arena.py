import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
d = json.load(open("arena_runs.json"))
fig, ax = plt.subplots(1, 4, figsize=(20, 5.2))
for a, (k, r) in zip(ax, d.items()):
    for o in r["obstacles"]:
        if o["type"] == "disc":
            a.add_patch(Circle((o["x"], o["z"]), o["r"], color="#ffb36b", alpha=.8)); a.add_patch(Circle((o["x"], o["z"]), o["r"] + .45, fill=False, ls="--", ec="gray", lw=.7))
        else:
            a.add_patch(Rectangle((o["x"] - o["hx"], o["z"] - o["hz"]), 2 * o["hx"], 2 * o["hz"], color="#ffb36b", alpha=.8))
    p = np.array(r["roots"]); a.plot(p[:, 0], p[:, 1], "b-", lw=1.4); a.plot(p[::28, 0], p[::28, 1], "k.", ms=3)
    a.plot(*[r["goal"]["x"]], r["goal"]["z"], "g*", ms=14); a.plot(0, 0, "ks", ms=5)
    a.set_xlim(-4, 14); a.set_ylim(9, -9); a.set_aspect("equal"); a.grid(alpha=.25)
    a.set_title(f'{k}: {r["reason"]}, {r["chunks"]} chunks\nminClear {r["minClearance"]} m, collisions(frames) {r["collisions"]}, risky chunks {r["risky"]}', fontsize=9)
    a.set_xlabel("x forward (m)"); a.set_ylabel("z right (m), axis flipped: left = up")
fig.tight_layout(); fig.savefig("arena_paths.png", dpi=70)

"""Export voxelized MotionBricks bodies (real generated motion) as raw 28^3 float32 fields for the Latent Matter simulator.

Layout matches the JS core: index = (z*N + y)*N + x, so the (x,y,z) occupancy array is transposed to z-major before ravel.
Writes cpu_probe/bodies/bodies.f32 and bodies.json (labels). Controls (sphere, thin tube ring) are added by the JS test.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_cpu import CLIPS, ROOT, Encoder, fk, load_bvh, make_session  # noqa: E402
from voxelize_probe import N, body_points, voxelize  # noqa: E402

OUT = ROOT / "cpu_probe/bodies"
OUT.mkdir(exist_ok=True)
CONFIGS = [("8cm_true", .08, 0.0), ("8cm_min1", .08, 1.0), ("8cm_min1.5", .08, 1.5), ("10cm_min1.5", .10, 1.5), ("10cm_min2", .10, 2.0)]
# (clip, start frame in the 30 Hz clip, frames of the generated 40-frame motion to export)
SEQS = [("walk", 60, [0, 16, 32]), ("jump_over_obstacle", 30, [0, 16, 32]), ("sit_on_chair", 20, [0, 16, 32]), ("idle", 40, [0])]


def main():
    sess, _ = make_session(4)
    n, D = 10, 36
    labels, fields = [], []
    for name, s, frames in SEQS:
        c = load_bvh(ROOT / CLIPS[name])
        loc = c.poses.numpy()[:: int(round(c.sample_rate / 30))]
        e = Encoder(c.skeleton)
        world = fk(loc, e.parents)
        s = min(s, loc.shape[0] - D - 5)
        out = sess.run(None, e.encode(world[s:s + 4], world[s + D:s + D + 1], [n])[0])[0][0, :4 * n]
        root, Pj = out[:, 0:3], out[:, 5:92].reshape(-1, 29, 3)
        for f in frames:
            pts = body_points(Pj[f], root[f])
            for cname, v, mr in CONFIGS:
                occ = voxelize(pts, v, mr)
                fields.append(occ.transpose(2, 1, 0).astype(np.float32).ravel())
                labels.append({"clip": name, "frame": f, "config": cname, "V": int(occ.sum())})
    arr = np.stack(fields)
    arr.tofile(OUT / "bodies.f32")
    (OUT / "bodies.json").write_text(json.dumps({"N": N, "count": len(labels), "bodies": labels}, indent=1))
    print("exported", len(labels), "bodies", arr.shape)


if __name__ == "__main__":
    main()

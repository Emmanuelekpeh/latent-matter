"""Can a MotionBricks body live in a 28^3 occupancy field? Generates real motion on CPU, voxelizes the 30-joint body as
capsules at several voxel sizes, reports volume / connected pieces / thinnest part, and renders max-projection images.

Joint positions from the model are root-ground-relative in the aligned frame (validated in probe_cpu.py), the root is the
model's own predicted global root, so absolute position = P + (root_x, 0, root_z).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_cpu import CLIPS, JOINTS, ROOT, Encoder, fk, load_bvh, make_session  # noqa: E402

N = 28
J = {n: i for i, n in enumerate(JOINTS)}
# (parent, child, radius in metres); head is a sphere at the Head joint
BONES = [
    ("Hips", "Spine1", .14), ("Spine1", "Spine2", .14), ("Spine2", "Chest", .15), ("Chest", "Neck1", .06), ("Neck1", "Neck2", .05), ("Neck2", "Head", .05),
    ("Chest", "LeftShoulder", .06), ("LeftShoulder", "LeftArm", .05), ("LeftArm", "LeftForeArm", .05), ("LeftForeArm", "LeftHand", .04),
    ("Chest", "RightShoulder", .06), ("RightShoulder", "RightArm", .05), ("RightArm", "RightForeArm", .05), ("RightForeArm", "RightHand", .04),
    ("Hips", "LeftLeg", .09), ("LeftLeg", "LeftShin", .08), ("LeftShin", "LeftFoot", .06), ("LeftFoot", "LeftToeBase", .05),
    ("Hips", "RightLeg", .09), ("RightLeg", "RightShin", .08), ("RightShin", "RightFoot", .06), ("RightFoot", "RightToeBase", .05),
]


def body_points(P, root):
    """P: (29,3) root-ground-relative joint positions, root: (3,) hips global. Returns (30,3) absolute positions."""
    pts = np.zeros((30, 3), np.float32)
    pts[0] = root
    pts[1:] = P + np.array([root[0], 0, root[2]], np.float32)
    return pts


def voxelize(pts, voxel, min_radius_vox=0.0, head_r=.10):
    """Capsule-union occupancy in a 28^3 grid centred on the body's bounding-box centre (so it fits). Returns bool grid."""
    c = (pts.min(0) + pts.max(0)) / 2
    g = np.stack(np.meshgrid(*[(np.arange(N) - (N - 1) / 2) * voxel + c[a] for a in range(3)], indexing="ij"), -1)  # (N,N,N,3)
    occ = np.zeros((N, N, N), bool)
    for a, b, r in BONES:
        r = max(r, min_radius_vox * voxel)
        pa, pb = pts[J[a]], pts[J[b]]
        ab = pb - pa
        t = np.clip(((g - pa) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        d = np.linalg.norm(g - (pa + t[..., None] * ab), axis=-1)
        occ |= d <= r
    hc = pts[J["Head"]] + np.array([0, .07, 0], np.float32)
    occ |= np.linalg.norm(g - hc, axis=-1) <= max(head_r, min_radius_vox * voxel)
    return occ


def stats(occ):
    lab26, n26 = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab26.ravel())[1:] if n26 else np.array([])
    dist = ndimage.distance_transform_edt(occ)
    return {"V": int(occ.sum()), "pieces": int(n26), "pieces_ge30": int((sizes >= 30).sum()), "max_thickness_vox": round(float(dist.max()), 2)}


def main():
    sess, _ = make_session(4)
    c = load_bvh(ROOT / CLIPS["walk"])
    loc = c.poses.numpy()[:: int(round(c.sample_rate / 30))]
    e = Encoder(c.skeleton)
    world = fk(loc, e.parents)
    n = 10
    D = 4 * (n - 1)
    s = 60
    inputs, _ = e.encode(world[s:s + 4], world[s + D:s + D + 1], [n])
    out = sess.run(None, inputs)[0][0, :4 * n]
    root, Pj = out[:, 0:3], out[:, 5:92].reshape(-1, 29, 3)
    frames = [0, 8, 16, 24, 32, 39]
    cfgs = [(0.06, 0.0, "6 cm voxels (human ~29 vox: does not fit)"), (0.08, 0.0, "8 cm voxels, true radii"),
            (0.08, 1.0, "8 cm voxels, limbs >= 1 voxel"), (0.08, 1.5, "8 cm voxels, limbs >= 1.5 voxel (chunky)"), (0.10, 1.5, "10 cm voxels, limbs >= 1.5 voxel")]
    rows = []
    for v, mr, label in cfgs:
        grids = []
        for f in frames:
            pts = body_points(Pj[f], root[f])
            grids.append(voxelize(pts, v, mr))
        st = [stats(g) for g in grids]
        height_vox = (body_points(Pj[0], root[0])[:, 1].max() - body_points(Pj[0], root[0])[:, 1].min() + .1) / v
        clipped = int(sum(1 for g in grids if g[0].any() or g[-1].any() or g[:, 0].any() or g[:, -1].any() or g[:, :, 0].any() or g[:, :, -1].any()))
        print(f"{label:46s} height {height_vox:5.1f} vox | V {[x['V'] for x in st]} | pieces(>=30 vox) {[x['pieces_ge30'] for x in st]} | thickest {[x['max_thickness_vox'] for x in st]} | frames touching border {clipped}/{len(frames)}")
        rows.append((label, grids))
    fig, axes = plt.subplots(len(rows), len(frames), figsize=(2.2 * len(frames), 2.4 * len(rows)))
    for r, (label, grids) in enumerate(rows):
        for k, g in enumerate(grids):
            ax = axes[r, k]
            ax.imshow(g.any(axis=2).T[::-1], cmap="gray_r", interpolation="nearest")  # front (x horizontal, y vertical)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"frame {frames[k]}", fontsize=8)
            if k == 0:
                ax.set_ylabel(label.replace(", ", "\n").replace(" (", "\n("), fontsize=6)
    fig.suptitle("Generated walk, 28^3 front projection (max over depth)", fontsize=9)
    fig.tight_layout()
    out_png = ROOT / "cpu_probe/voxel_walk_front.png"
    fig.savefig(out_png, dpi=110)
    print("wrote", out_png)
    # side view for the chunky config to inspect depth structure
    fig2, ax2 = plt.subplots(2, len(frames), figsize=(2.2 * len(frames), 4.6))
    for k, g in enumerate(rows[2][1]):
        ax2[0, k].imshow(g.any(axis=2).T[::-1], cmap="gray_r", interpolation="nearest")
        ax2[1, k].imshow(g.any(axis=0).T[::-1], cmap="gray_r", interpolation="nearest")
        for a in ax2[:, k]:
            a.set_xticks([]); a.set_yticks([])
        ax2[0, k].set_title(f"frame {frames[k]}", fontsize=8)
    ax2[0, 0].set_ylabel("front", fontsize=8); ax2[1, 0].set_ylabel("side", fontsize=8)
    fig2.suptitle("8 cm voxels, limbs >= 1 voxel: front and side", fontsize=9)
    fig2.tight_layout()
    fig2.savefig(ROOT / "cpu_probe/voxel_walk_front_side.png", dpi=110)
    print("wrote", ROOT / "cpu_probe/voxel_walk_front_side.png")


if __name__ == "__main__":
    main()

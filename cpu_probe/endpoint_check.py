"""Per-frame error of the generated motion vs the real clip, to validate the NumPy encoder: the first token must sit on
the context poses and the last token on the target pose (frames 4n-4 .. 4n-1)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_cpu import CLIPS, ROOT, Encoder, aligned_gt, fk, load_bvh, make_session  # noqa: E402

n = 10
D = 4 * (n - 1)
sess, _ = make_session(4)
rng = np.random.default_rng(1)
per_frame = []
for name, rel in CLIPS.items():
    c = load_bvh(ROOT / rel)
    loc = c.poses.numpy()[:: int(round(c.sample_rate / 30))]
    e = Encoder(c.skeleton)
    world = fk(loc, e.parents)
    for s in rng.integers(0, loc.shape[0] - 4 * n - 2, size=8):
        inputs, (ap, aq) = e.encode(world[s:s + 4], world[s + D:s + D + 1], [n])
        pred = sess.run(None, inputs)[0][0, :4 * n, 5:92].reshape(-1, 29, 3)
        gt = aligned_gt(world[s:s + 4 * n], e, ap, aq)
        g2 = gt[:, 1:] - np.stack([gt[:, 0, 0], np.zeros(4 * n), gt[:, 0, 2]], -1)[:, None]
        per_frame.append(np.linalg.norm(pred - g2, axis=-1).mean(-1))
pf = 100 * np.mean(per_frame, 0)
print("per-frame MPJPE (cm), frames 0..%d:" % (4 * n - 1))
print(" ".join(f"{v:5.1f}" for v in pf))
print(f"context region (0-3): {pf[:4].mean():.2f} cm | middle (8-31): {pf[8:32].mean():.2f} cm | target region ({4*n-4}-{4*n-1}): {pf[-4:].mean():.2f} cm")

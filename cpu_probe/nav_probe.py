import sys, numpy as np
sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S
np.set_printoptions(precision=2, suppress=True, linewidth=200)
eng = S.Engine(2); enc = eng.clips["walk"]["enc"]
L = 1.1
print("A) arc geometry from a straight walking start: yaw cmd -> achieved heading change, chord direction (deg from start heading, + = left), chord length, ctx_err")
for yaw in (-.7, -.5, -.3, 0, .3, .5, .7):
    rows = []
    for rep in range(1):
        sess, w0 = eng.chain_start("walk", 40, "thin")
        # one settling straight chunk first so the context is generated, not clip
        wn, d = eng.chain_step(sess, "walk", 100, 8, L, 0, 0.0)
        p0 = wn[-1, enc.m2p[0], :3].copy(); _, h0, r0 = S.egocentric_points(enc, wn)
        dx, dz = L*np.cos(yaw/2), -L*np.sin(yaw/2)
        wn, d = eng.chain_step(sess, "walk", 100, 8, dx, dz, yaw)
        pts, h, root = S.egocentric_points(enc, wn)
        dv = root[-1] - r0[-1]
        chord = np.arctan2(dv[0], dv[2])  # heading convention: forward=(sin h, cos h)
        dh = np.degrees(np.unwrap([h0[-1], h[-1]])[1] - h0[-1])
        rows.append((np.degrees(yaw), dh, np.degrees(chord - h0[-1]), np.hypot(dv[0], dv[2]), d["ctx_err_cm"]))
    print("  yaw %+5.0f deg -> heading change %+6.1f, chord dir %+6.1f deg, length %.2f m, ctx_err %.1f cm" % rows[0])
print("B) stop: walk x3 then idle target (dx 0.5), then 2 more idle chunks (dx 0): root speed per chunk, volumes, finite")
sess, w0 = eng.chain_start("walk", 40, "thin")
for k in range(3): eng.chain_step(sess, "walk", 100, 8, L, 0, 0.0)
prev = None
for k, (clip, fr, dx) in enumerate([("idle", 40, 0.5), ("idle", 60, 0.0), ("idle", 80, 0.0)]):
    wn, d = eng.chain_step(sess, clip, fr, 8, dx, 0, 0.0)
    pts, h, root = S.egocentric_points(enc, wn)
    sp = np.linalg.norm(np.diff(root[:, [0, 2]], axis=0), axis=1) * 30
    vox = S.voxelize_ego(pts, sess["y0"], "thin")
    print(f"  chunk {k} ({clip}): speed m/s start {sp[0]:.2f} mid {sp[len(sp)//2]:.2f} end {sp[-1]:.2f}; displacement {np.linalg.norm(root[-1,[0,2]]-root[0,[0,2]]):.2f} m; vol {vox.sum(1).min()}-{vox.sum(1).max()}; ctx_err {d['ctx_err_cm']:.1f}")
print("C) walk chain with each chunk using a different walk target frame (gait phase): speed/err")
sess, w0 = eng.chain_start("walk", 40, "thin")
for fr in (60, 80, 100, 120, 140, 160):
    wn, d = eng.chain_step(sess, "walk", fr, 8, L, 0, 0.0); pts, h, root = S.egocentric_points(enc, wn)
    print(f"  frame {fr}: advance {np.linalg.norm(root[-1,[0,2]]-root[0,[0,2]]):.2f} m, ctx_err {d['ctx_err_cm']:.1f}")

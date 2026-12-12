import sys, numpy as np
sys.path.insert(0, r"C:\Users\emman\Downloads\latent matter\sidecar")
import mb_sidecar as S
np.set_printoptions(precision=1, suppress=True, linewidth=200)
eng = S.Engine(2); c = eng.clips["walk"]; enc = c["enc"]
for yaw in (0.0, 0.35):
    sess, w0 = eng.chain_start("walk", 40, "thin")
    allw = [w0]
    for k in range(3):
        wn, d = eng.chain_step(sess, "walk", 100, 8, 1.1, 0.0, yaw); allw.append(wn)
    W = np.concatenate(allw)  # frames 0..3 ctx, then 28 per chunk
    P = W[:, enc.m2p, :3]
    disp = np.linalg.norm(P[1:] - P[:-1], axis=-1).mean(1) * 100  # cm/frame mean over joints (world, so includes travel)
    # egocentric: de-rotated about root and re-centred => limb motion only
    pts, h, root = S.egocentric_points(enc, W)
    rel = pts - np.stack([root[:,0], np.zeros(len(root)), root[:,2]], -1)[:, None]
    disp_e = np.linalg.norm(rel[1:] - rel[:-1], axis=-1).mean(1) * 100
    b = [3, 3 + 28, 3 + 56]  # index of diff between frame b and b+1 ; boundary between chunks at emitted index
    print(f"yaw {yaw}: ego mean joint disp cm/frame median {np.median(disp_e):.2f}, p90 {np.percentile(disp_e,90):.2f}; at boundaries (frames [{3+28-2}..{3+28+2}]):", disp_e[3+28-3:3+28+2], "| second:", disp_e[3+56-3:3+56+2])
    print("   world disp around boundary:", disp[3+28-3:3+28+2])
    vox = S.voxelize_ego(pts, sess["y0"], "thin")
    iou = [float((vox[i] & vox[i+1]).sum() / max(1, (vox[i] | vox[i+1]).sum())) for i in range(len(vox)-1)]
    print("   voxel IoU around first boundary:", np.round(iou[3+28-4:3+28+3], 2), " median", round(float(np.median(iou)),2))

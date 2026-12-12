"""Encode dataset3 (every frame and every placed goal pose) with the trained pose AE -> dataset3/latents.npz {Z [F,L], G [S,L], gsid [S]} (raw, un-normalised latents).
    .torch-cpu\\Scripts\\python.exe encode_dataset3.py [--threads 6]"""
import argparse

import numpy as np
import torch

import lm_data as D
from lm_models import PoseAE

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=0)
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
ck = torch.load("pose_ae.pt")
ae = PoseAE(ck["latent"], ck["width"]); ae.load_state_dict(ck["state"]); ae.eval()
bits, stream, t_all, streams, first, clips = D.load("dataset3")
dep = [np.load(p) for p in sorted((D.HERE / "dataset3").glob("deploy_part*.npz"))]
gsid, gbits = np.concatenate([d["sid"] for d in dep]), np.concatenate([d["goal_bits"] for d in dep])


def enc(b):
    out = []
    with torch.no_grad():
        for i in range(0, len(b), 256):
            x = torch.from_numpy(np.unpackbits(b[i:i + 256], axis=1)[:, :D.COUNT].astype(np.float32)).view(-1, 1, D.N, D.N, D.N)
            out.append(ae.encode(x).numpy())
    return np.concatenate(out).astype(np.float32)


Z, G = enc(bits), enc(gbits)
np.savez(D.HERE / "dataset3" / "latents.npz", Z=Z, G=G, gsid=gsid)
print(f"encoded {len(Z)} frames and {len(G)} goal poses, latent {Z.shape[1]}")

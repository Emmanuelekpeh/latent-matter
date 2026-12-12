"""Encode the chain data with the trained pose AE: chain_data/latents.npz {Z [F,L], Zm [F,L] (left/right mirrored voxels), G [C,L], Gm [C,L]} raw un-normalised latents.
    .torch-cpu\\Scripts\\python.exe encode_chain.py [--threads 4] [--name chain_data]"""
import argparse

import numpy as np
import torch

import lm_chain
import lm_data as D
from lm_models import PoseAE

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--name", default="chain_data")
a = ap.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
ck = torch.load("pose_ae.pt")
ae = PoseAE(ck["latent"], ck["width"]); ae.load_state_dict(ck["state"]); ae.eval()
d = lm_chain.load(a.name)


def enc(b, mirror):
    out = []
    with torch.no_grad():
        for i in range(0, len(b), 256):
            x = torch.from_numpy(np.unpackbits(b[i:i + 256], axis=1)[:, :D.COUNT].astype(np.float32)).view(-1, 1, D.N, D.N, D.N)
            out.append(ae.encode(D.mirror(x) if mirror else x).numpy())
    return np.concatenate(out).astype(np.float32)


np.savez(D.HERE / a.name / "latents.npz", Z=enc(d["bits"], False), Zm=enc(d["bits"], True), G=enc(d["gbits"], False), Gm=enc(d["gbits"], True))
print(f"encoded {len(d['bits'])} frames and {len(d['gbits'])} goal poses (plain + mirrored), {len(d['T'])} chunks / {len(np.unique(d['chain']))} chains")

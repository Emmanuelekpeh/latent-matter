"""Loader for the chain data (gen_chain_data.py -> chain_data/part*.npz) + its encoded latents (encode_chain.py). One view for the v3 trainer and evaluator.
Chunk c has T_c frames (4 context + emitted) starting at off[c]; root[F,4] = world x,y,z,heading (heading unwrapped inside each chunk); goal root/heading per chunk
(heading brought to the branch closest to the chunk's heading at frame 3)."""
import json

import numpy as np

import lm_data as D


def load(name="chain_data"):
    parts = sorted((D.HERE / name).glob("part*.npz"))
    if not parts:
        raise FileNotFoundError(f"no parts in {D.HERE / name}")
    bits, root, gbits, goal, meta = [], [], [], [], []
    for p in parts:
        z = np.load(p)
        bits.append(z["bits"]); root.append(z["root"]); gbits.append(z["goal_bits"]); goal.append(z["goal"])
        meta += json.loads(p.with_suffix(".json").read_text())["chunks"]
    bits, root, gbits, goal = np.concatenate(bits), np.concatenate(root).astype(np.float32), np.concatenate(gbits), np.concatenate(goal).astype(np.float32)
    T = np.array([m["frames"] for m in meta])
    off = np.concatenate([[0], np.cumsum(T)[:-1]])
    if off[-1] + T[-1] != len(bits) or len(root) != len(bits):
        raise RuntimeError("chain data: frame counts do not add up")
    for c in range(len(meta)):  # unwrap heading per chunk, goal heading to the nearest branch of the chunk's heading at frame 3
        s = slice(off[c], off[c] + T[c])
        root[s, 3] = np.unwrap(root[s, 3])
        goal[c, 3] = root[off[c] + 3, 3] + (goal[c, 3] - root[off[c] + 3, 3] + np.pi) % (2 * np.pi) - np.pi
    chain = np.array([m["chain"] for m in meta])
    return dict(bits=bits, root=root, gbits=gbits, goal=goal, meta=meta, T=T, off=off, chain=chain)


def split(chain, val_frac=0.1, seed=5):
    """Whole chains go to train or val (a chain's chunks share the same start pose/clip family, so they must not be split)."""
    ids = np.unique(chain)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    nv = max(1, int(len(ids) * val_frac))
    val = set(ids[:nv].tolist())
    mask = np.array([c in val for c in chain])
    return np.where(~mask)[0], np.where(mask)[0]

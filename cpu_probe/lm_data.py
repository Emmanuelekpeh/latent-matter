"""Shared loader/splits for the learned pose / motion models (dataset2: real MotionBricks voxel streams over the 38 SOMA clips).
Frames stay bit-packed in RAM (2744 B each) and are unpacked per batch.  Splits are by whole stream / whole clip so nothing leaks."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 28
COUNT = N ** 3
HOLDOUT_SEED = 77
N_HOLDOUT_CLIPS = 5


def load(dirname="dataset2"):
    parts = sorted((HERE / dirname).glob("part*.npz"))
    if not parts:
        raise FileNotFoundError("no dataset parts in " + str(HERE / dirname))
    bits, stream, t, streams = [], [], [], {}
    clips = None
    for p in parts:
        z = np.load(p)
        bits.append(z["bits"]); stream.append(z["stream"]); t.append(z["t"])
        meta = json.loads(p.with_suffix(".json").read_text())
        clips = meta["clips"]
        for s in meta["streams"]:
            streams[s["stream"]] = s
    bits, stream, t = np.concatenate(bits), np.concatenate(stream), np.concatenate(t)
    # offset of each stream's first frame (frames of a stream are contiguous and in time order)
    first = {}
    for i, s in enumerate(stream):
        if s not in first:
            first[int(s)] = i
    return bits, stream, t, streams, first, clips


def unpack(bits, idx):
    """bits [F,2744] -> float32 [len(idx), COUNT] occupancy."""
    return np.unpackbits(bits[idx], axis=1)[:, :COUNT].astype(np.float32)


def splits(streams, clips):
    """Returns dict of stream-id sets: train, val (held-out streams), holdout_clips (list), unseen (streams touching a held-out clip, never trained on)."""
    rng = np.random.default_rng(HOLDOUT_SEED)
    hold = sorted(rng.choice(clips, size=N_HOLDOUT_CLIPS, replace=False).tolist())
    unseen = {sid for sid, s in streams.items() if s["ctx"] in hold or s["tgt"] in hold}
    rest = sorted(set(streams) - unseen)
    rng.shuffle(rest)
    nval = max(1, len(rest) // 10)
    return {"train": set(rest[nval:]), "val": set(rest[:nval]), "unseen": unseen, "holdout_clips": hold}


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return (a & b).sum(-1) / np.maximum(1, (a | b).sum(-1))


def mirror(x):
    """Left-right mirror of [B,1,N,N,N] (z-major layout: dims are z,y,x; the body walks along x, so left/right is z)."""
    return x.flip(2)

"""Closed-loop rollout of MotionNet3 (torch, no grad) + the chaining step the sidecar mirrors:
 rollout(): from a 4-frame history (latents, world root, heading) and a goal, produce n frames (latent, root, heading).
 chain_command(): re-express a recorded command (goal offset in the BODY frame of the chunk's last context frame) at the model's OWN current pose."""
import numpy as np
import torch

from lm_models import body_feats, body_step


@torch.no_grad()
def rollout(net, hist, rhist, hhist, zg, gpos, gh, sign, n, g):
    """hist [B,4,L] normalised latents; rhist [B,4,3]; hhist [B,4] (unwrapped); zg [B,L]; gpos [B,3]; gh [B]; sign [B]; n frames to generate; g = frame index of the goal (4*(tokens-1)),
    the first generated frame has index 4 (frame 3 is the last context frame). Returns z [B,n,L], pos [B,n,3], h [B,n]."""
    zs, ps, hs = [], [], []
    for k in range(n):
        tau = torch.full((len(hist),), (g - (3 + k)) / 30.0)
        dz, out = net(hist, zg, tau, body_feats(rhist, hhist, gpos, gh, sign))
        p, h = body_step(rhist[:, -1], hhist[:, -1], out, sign)
        z = hist[:, -1] + dz
        hist = torch.cat([hist[:, 1:], z[:, None]], 1)
        rhist = torch.cat([rhist[:, 1:], p[:, None]], 1)
        hhist = torch.cat([hhist[:, 1:], h[:, None]], 1)
        zs.append(z); ps.append(p); hs.append(h)
    return torch.stack(zs, 1), torch.stack(ps, 1), torch.stack(hs, 1)


def chain_command(own_pos3, own_h3, true_pos3, true_h3, goal, goal_h, sign=1.0):
    """The recorded goal (world root `goal` [3], heading goal_h) as a body-frame command at the TRUE pose (true_pos3, true_h3), re-applied at the own pose
    (own_pos3, own_h3): same forward / right offset and relative heading, the goal height stays absolute. Returns (gpos [3], gh)."""
    d = goal - true_pos3
    ft = np.array([np.sin(true_h3), np.cos(true_h3)]); rt = np.array([-np.cos(true_h3), np.sin(true_h3)])
    fwd, right = float(d[[0, 2]] @ ft), float(d[[0, 2]] @ rt)
    fo = np.array([np.sin(own_h3), np.cos(own_h3)]); ro = np.array([-np.cos(own_h3), np.sin(own_h3)])
    xz = own_pos3[[0, 2]] + fwd * fo + right * ro
    return np.array([xz[0], goal[1], xz[1]], np.float32), float(own_h3 + (goal_h - true_h3))

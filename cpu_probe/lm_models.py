"""Models shared by the pose-AE / motion-model trainers and evaluators (torch, CPU)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

import lm_data as D


class PoseAE(nn.Module):
    """28^3 occupancy <-> latent. Encoder rounds 28->14->7->4, the decoder doubles 4->32 and crops back to 28."""

    def __init__(self, latent, w):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv3d(1, w, 3, 2, 1), nn.GELU(), nn.Conv3d(w, 2 * w, 3, 2, 1), nn.GELU(), nn.Conv3d(2 * w, 4 * w, 3, 2, 1), nn.GELU(),
                                 nn.Flatten(), nn.Linear(4 * w * 4 * 4 * 4, latent))
        self.fc = nn.Sequential(nn.Linear(latent, 4 * w * 4 * 4 * 4), nn.GELU())
        self.dec = nn.Sequential(nn.ConvTranspose3d(4 * w, 2 * w, 4, 2, 1), nn.GELU(), nn.ConvTranspose3d(2 * w, w, 4, 2, 1), nn.GELU(), nn.ConvTranspose3d(w, 1, 4, 2, 1))
        self.w = w

    def encode(self, x):
        return self.enc(x)

    def decode(self, z):
        n = D.N
        return self.dec(self.fc(z).view(-1, 4 * self.w, 4, 4, 4))[:, :, :n, :n, :n]

    def forward(self, x):
        return self.decode(self.encode(x))


def voxel_loss(logit, y, pw=12.0):
    """Positive-weighted BCE + soft IoU (occupancy is ~1% of the grid)."""
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(pw))
    p = torch.sigmoid(logit)
    inter = (p * y).flatten(1).sum(1)
    union = (p + y - p * y).flatten(1).sum(1)
    return bce + (1 - inter / union.clamp(min=1)).mean()


class MotionNet(nn.Module):
    """next-latent delta from [z_t, 3 velocities (history of 4), goal - z_t, time-to-go features]."""

    def __init__(self, latent, hidden=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent * 5 + 3, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, latent))

    @staticmethod
    def feats(hist, zg, tau):
        """hist [B,4,L] oldest..newest (normalised latents); zg [B,L]; tau [B] seconds to the target pose (negative after it)."""
        z = hist[:, -1]
        v = [hist[:, -1] - hist[:, -2], hist[:, -2] - hist[:, -3], hist[:, -3] - hist[:, -4]]
        t = torch.stack([tau, tau * tau, (tau <= 0).float()], 1)
        return torch.cat([z, *v, zg - z, t], 1)

    def forward(self, hist, zg, tau):
        return self.net(self.feats(hist, zg, tau))


class MotionNet2(nn.Module):
    """v2: residual LayerNorm MLP with two heads. Inputs: the v1 features + root features (3 root velocities in m/s, current root height, the remaining
    x/z offset to the commanded goal root). Outputs: next-latent delta and root velocity (m/s, aligned frame, x forward / z right; r_next = r + v/30)."""

    ROOT_F = 12

    def __init__(self, latent, hidden=768, blocks=3):
        super().__init__()
        self.inp = nn.Linear(latent * 5 + 3 + self.ROOT_F, hidden)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Linear(hidden * 2, hidden)) for _ in range(blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.dz = nn.Linear(hidden, latent)
        self.vel = nn.Linear(hidden, 3)
        for head in (self.dz, self.vel):  # start as 'hold still, zero velocity' so the closed-loop unroll does not begin from noise
            nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)

    @staticmethod
    def feats(hist, zg, tau, rhist, rg):
        """hist [B,4,L]; zg [B,L]; tau [B]; rhist [B,4,3] root positions oldest..newest (m); rg [B,2] remaining goal offset in x,z (m)."""
        base = MotionNet.feats(hist, zg, tau)
        v = [(rhist[:, -1] - rhist[:, -2]) * 30, (rhist[:, -2] - rhist[:, -3]) * 30, (rhist[:, -3] - rhist[:, -4]) * 30]
        return torch.cat([base, *v, rhist[:, -1, 1:2], rg], 1)

    def forward(self, hist, zg, tau, rhist, rg):
        h = self.inp(self.feats(hist, zg, tau, rhist, rg))
        for b in self.blocks:
            h = h + b(h)
        h = self.norm(h)
        return self.dz(h), self.vel(h)


class MotionNet3(nn.Module):
    """v3 (turning + chaining): MotionNet2's residual trunk with BODY-FRAME root features and a heading head.
    Root features (all in the current body frame, right axis already multiplied by the mirror sign): 3 past root offsets scaled to velocities (m/s, fwd/up/right),
    3 past heading rates (rad/s), current root height, goal offset (fwd, up, right) in m, goal heading relative to the current heading (rad, wrapped).
    Outputs: next-latent delta, root velocity (m/s, fwd/up/right), heading rate (rad/s; > 0 = turn left)."""

    ROOT_F = 9 + 3 + 1 + 3 + 1

    def __init__(self, latent, hidden=768, blocks=3):
        super().__init__()
        self.inp = nn.Linear(latent * 5 + 3 + self.ROOT_F, hidden)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Linear(hidden * 2, hidden)) for _ in range(blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.dz = nn.Linear(hidden, latent)
        self.vel = nn.Linear(hidden, 4)
        for head in (self.dz, self.vel):
            nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)

    def forward(self, hist, zg, tau, rfeat):
        """hist [B,4,L]; zg [B,L]; tau [B]; rfeat [B,ROOT_F] (see body_feats)."""
        h = self.inp(torch.cat([MotionNet.feats(hist, zg, tau), rfeat], 1))
        for b in self.blocks:
            h = h + b(h)
        h = self.norm(h)
        return self.dz(h), self.vel(h)


def wrap(a):
    return torch.remainder(a + torch.pi, 2 * torch.pi) - torch.pi


def body_feats(rhist, hhist, rgoal, hgoal, sign):
    """Root features in the current body frame. rhist [B,4,3] world root (x,y,z) oldest..newest; hhist [B,4] unwrapped heading (forward = (sin h, cos h) in (x,z));
    rgoal [B,3], hgoal [B] world goal root / heading; sign [B] = +1, or -1 for mirrored samples (right axis and turn direction flip). Returns [B, MotionNet3.ROOT_F]."""
    h = hhist[:, -1]
    f = torch.stack([torch.sin(h), torch.cos(h)], 1)  # forward in (x,z)
    r = torch.stack([-torch.cos(h), torch.sin(h)], 1)  # right in (x,z)

    def body(d):  # [B,3] world displacement -> fwd, up, right (mirror applied to right)
        return torch.stack([(d[:, [0, 2]] * f).sum(1), d[:, 1], sign * (d[:, [0, 2]] * r).sum(1)], 1)

    pos, hh = rhist[:, -1], hhist[:, -1]
    past = [body(pos - rhist[:, -1 - k]) * (30.0 / k) for k in (1, 2, 3)]
    hr = [sign * (hh - hhist[:, -1 - k]) * (30.0 / k) for k in (1, 2, 3)]
    g = body(rgoal - pos)
    return torch.cat([*past, torch.stack(hr, 1), pos[:, 1:2], g, (sign * wrap(hgoal - hh))[:, None]], 1)


def body_step(rpos, h, out, sign):
    """Integrate the model's root output: out [B,4] (fwd, up, right, heading rate; mirrored frame) -> next world position [B,3] and heading [B]."""
    f = torch.stack([torch.sin(h), torch.cos(h)], 1)
    r = torch.stack([-torch.cos(h), torch.sin(h)], 1)
    dxz = out[:, 0:1] * f + (sign * out[:, 2])[:, None] * r
    d = torch.stack([dxz[:, 0], out[:, 1], dxz[:, 1]], 1)
    return rpos + d / 30.0, h + sign * out[:, 3] / 30.0

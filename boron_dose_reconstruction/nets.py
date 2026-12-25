"""Learned parts. Every network sees a patient only through physics: the Poisson solve with that patient's matrix.
No network ever receives raw detector positions, except the count denoiser of the 'denoise first' variant.

unrolled : solve -> network -> solve -> network -> solve     (network proposes prior mean and width, physics decides)
post     : solve -> network                                  (network has the last word)
pick     : solve -> network -> tumour probability per cell   (candidate for a separate final optimisation)
denoise  : counts -> network -> cleaner counts
"""
import numpy as np
import torch
from torch import nn
from methods import C0, Prior, solve, spread
from physics import XC, UP
PERM = np.lexsort((np.arange(1000), UP)); INV = np.argsort(PERM)      # 2 cm cells sorted by 4 cm voxel: (125, 8)
GEO = torch.tensor(np.stack([XC[:, 2], np.hypot(XC[:, 0], XC[:, 1])], 1) / 10, dtype=torch.float32)
F32 = torch.float32


class Block(nn.Module):
    """Small 3D convolution network on the 5x5x5 grid; the 8 cells of each voxel are channels."""
    def __init__(self, fin, fout, width=48, depth=3):
        super().__init__(); self.a = nn.Conv3d(fin * 8, width, 1); self.b = nn.ModuleList([nn.Conv3d(width, width, 3, padding=1) for _ in range(depth)]); self.c = nn.ModuleList([nn.Conv3d(width, width, 1) for _ in range(depth)])
        self.o = nn.Conv3d(width, fout * 8, 1); nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias); self.fout = fout
    def forward(self, x):                                             # (n, 1000, features)
        n = len(x); h = self.a(x[:, PERM].reshape(n, 5, 5, 5, -1).permute(0, 4, 1, 2, 3))
        for b, c in zip(self.b, self.c): h = h + c(nn.functional.gelu(b(nn.functional.gelu(h))))
        return self.o(h).permute(0, 2, 3, 4, 1).reshape(n, 1000, self.fout)[:, INV]


def features(c, sd, level, B, prev=None):
    """Voxel features in units of the patient's own normal-tissue level."""
    l = level[:, None]; r = c / l - 1; Y = B['Y'] / B['Y'].amax(1, keepdim=True)
    f = [r, sd / l, r / (sd / l + .05), torch.log(Y + 1e-4) / 5, B['mass'] / 8, *(GEO.to(c.device)[None].expand(len(c), -1, -1).unbind(-1))]
    return torch.stack(f if prev is None else f + [prev / l - 1], -1)


def level_of(c, B): w = B['mass'] * B['Y'] ** .5; return ((c * w).sum(1) / w.sum(1)).clamp(min=1.)


def start(parts, kdiag, B):
    """First solve with the fixed smooth prior: map, its uncertainty and the normal-tissue level. Nothing here is learned."""
    with torch.no_grad(): c, L, KA = solve(parts, B['b'], B['E'], B['y'], torch.full_like(B['Y'], C0), iters=4); return c, spread(kdiag, None, L, KA), level_of(c, B)


class Unrolled(nn.Module):
    def __init__(self, rounds=2, last='solve', width=48):
        super().__init__(); self.rounds, self.last = rounds, last; self.nets = nn.ModuleList([Block(7 + (k > 0), 2, width) for k in range(rounds)])
    def forward(self, parts, kdiag, B):
        c, sd, level = start(parts, kdiag, B); prev = None
        for k, net in enumerate(self.nets):
            o = net(features(c, sd, level, B, prev)); m = level[:, None] * torch.exp(o[..., 0].clamp(-2, 2)); extra = (level[:, None] * 1.5 * torch.sigmoid(o[..., 1] - 2)) ** 2 * B['ok']; prev = m
            if k == self.rounds - 1 and self.last == 'net': return m, None, None, None
            c, L, KA = solve(parts, B['b'], B['E'], B['y'], m, extra, iters=4); sd = spread(kdiag, extra, L, KA)
        return c, sd, m, extra


class Pick(nn.Module):
    def __init__(self, width=48): super().__init__(); self.net = Block(7, 1, width)
    def forward(self, parts, kdiag, B):
        c, sd, level = start(parts, kdiag, B); return self.net(features(c, sd, level, B))[..., 0] - 3., level


DENOISE_MAX = 10 ** 10.3                         # trained up to here; with more neutrons there is almost no noise left and the counts stay as they are
class Denoise(nn.Module):
    """Counts -> cleaner counts. Works on square-root (Anscombe) residuals from the uniform-boron fit."""
    def __init__(self, width=256): super().__init__(); self.f = nn.Sequential(nn.Linear(480, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 160)); nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)
    def forward(self, B, fit):
        a = lambda v: 2 * torch.sqrt(v + .375); lam = fit * B['E'][:, None]; s = a(lam); r = a(B['y']) - s; scale = torch.log10(B['E'])[:, None].expand(-1, 160) / 10
        z = s + s * .3 * torch.tanh(self.f(torch.cat([r / (1 + .05 * s), torch.log10(lam + 1) / 4, scale], 1))); return torch.where(B['E'][:, None] > DENOISE_MAX, B['y'], ((z / 2) ** 2 - .375).clamp(min=.01)), z


def batch(d, i):
    """Slice of a Data object as float32 tensors."""
    t = lambda a: torch.as_tensor(a[i], dtype=F32); B = {k: t(getattr(d, k)) for k in ('b', 'E', 'y', 'Y', 'mass', 'ok', 'gy')}; B['body'] = d.body[i]; return B


def uniform_rate(parts, B):
    """Expected rate per neutron of the best uniform-boron fit."""
    s = parts[0].sum(2); c = torch.full((len(s), 1), C0, device=s.device); E = B['E'][:, None]
    for _ in range(15): lam = (s * c + B['b']); c = (c + ((s * (B['y'] / E / lam - 1)).sum(1) / (s * s / lam).sum(1))[:, None]).clamp(min=.1)
    return s * c + B['b']

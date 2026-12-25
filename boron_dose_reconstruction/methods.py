"""Reconstructions without trained models, and the numerical solver shared by all hybrids. Unknown: boron c [ppm] in 2 cm cells.

    counts ~ Poisson(E * (A c + k b)) with 2% extra model error,   k = background level, prior 1 +- 0.1,   c ~ Normal(m, K)

Dose = c * Y * gy (captures per ppm, Gy per capture), so an error of the flux level cancels wherever the data decide.
The solve is done in data space (160 x 160), which makes 1000 unknown cells cheap.
"""
import numpy as np
import torch
from physics import UP, XC, XF, cell_sum
C0, TAU, BSD = 10., 10., .10                     # prior mean and spread of the normal-tissue level; background prior
D2 = ((XC[:, None] - XC[None]) ** 2).sum(-1)
HYPER = dict(smooth=1.5, length=5., rough=4.)    # prior inside the learned methods (fixed before training)
TUNED = dict(smooth=3., length=3., rough=1.)     # prior of the plain optimiser, tuned on validation (tune.py)
MODEL = .02                                      # assumed relative error of the predicted rates (imperfect matrix), tuned likewise


def kernel(smooth, length, rough): return TAU ** 2 + smooth ** 2 * np.exp(-D2 / (2 * length ** 2)) + rough ** 2 * np.eye(1000)


class Prior:
    """K A^T and A K A^T for a set of bodies; torch tensors, ready for batches."""
    def __init__(self, A, hyper=None, dtype=torch.float64, device='cpu'):
        self.K = torch.as_tensor(kernel(**(hyper or HYPER)), dtype=dtype, device=device); self.A = torch.as_tensor(A, dtype=dtype, device=device); self.KA = self.K @ self.A.mT; self.AKA = self.A @ self.KA; self.kdiag = self.K.diagonal()
    def take(self, i): return self.A[i], self.KA[i], self.AKA[i]


def solve(parts, b, E, y, m, extra=None, iters=6, model=None):
    """Poisson posterior mode by iteratively reweighted least squares (Fisher scoring; positivity by clipping).

    parts = (A, KA, AKA) for each scan; m (n,1000) prior mean; extra (n,1000) additional prior variance per cell.
    Returns c, gain-ready Cholesky factor and K_total A^T (for the posterior covariance).
    """
    A, KA, AKA = parts
    if extra is not None: X = extra[..., None] * A.mT; KA = KA + X; AKA = AKA + A @ X
    base = AKA + BSD ** 2 * b[..., :, None] * b[..., None, :]; Am = (A @ m[..., None])[..., 0]; r = y / E[:, None] - Am - b; lam = (y + 1).clamp(min=1.) / E[:, None]; floor = .3 / E[:, None]; e2 = (MODEL if model is None else model) ** 2
    with torch.no_grad():                                                                           # gradients flow through the last iteration only
        for _ in range(iters - 1): noise = lam / E[:, None] + e2 * lam ** 2; w = torch.cholesky_solve(r[..., None], torch.linalg.cholesky(base + torch.diag_embed(noise))); lam = torch.maximum(y / E[:, None] - noise * w[..., 0], floor)   # fitted rate = data minus fitted noise
    L = torch.linalg.cholesky(base + torch.diag_embed(lam / E[:, None] + e2 * lam ** 2)); w = torch.cholesky_solve(r[..., None], L)
    return (m + (KA @ w)[..., 0]).clamp(min=0), L, KA


def spread(kdiag, extra, L, KA):
    """Posterior standard deviation of each cell."""
    v = kdiag + (0 if extra is None else extra); return (v - torch.linalg.solve_triangular(L, KA.mT, upper=False).square().sum(-2)).clamp(min=1e-6).sqrt()


def gp(d, prior, m=None, extra=None, model=None):
    """Plain optimisation: Poisson likelihood + smooth prior. No training."""
    t = lambda a: torch.as_tensor(a, dtype=torch.float64); m = np.full((d.n, 1000), C0) if m is None else m
    return solve(prior.take(d.body), t(d.b), t(d.E), t(d.y), t(m), None if extra is None else t(extra), model=model)[0].numpy()


def uniform(d):
    """One number per patient: the same boron everywhere. The baseline any imaging method has to beat."""
    s = d.A.sum(2) * d.E[:, None]; bb = d.b * d.E[:, None]; c = np.full(d.n, C0)
    for _ in range(30): lam = s * c[:, None] + bb; c = np.maximum(c + (s * (d.y / lam - 1)).sum(1) / (s * s / lam).sum(1), .01)
    return np.repeat(c[:, None], 1000, 1)


def mlem(d, iterations, kind='uniform4'):
    """MLEM from a uniform start, stopped early. Yields the map after each requested number of iterations.

    uniform4: the 4 cm voxels of v2 with uniform emission (baseline);  weighted4: 4 cm voxels, emission weighted with the flux;  fine2: 2 cm cells.
    """
    A = d.A4 if kind == 'uniform4' else d.A @ np.eye(125)[UP] if kind == 'weighted4' else d.A; s = A.sum(1) * d.E[:, None]; bb = d.b * d.E[:, None]; c = uniform(d)[:, :A.shape[2]]
    for i in range(1, max(iterations) + 1):
        lam = (A @ c[..., None])[..., 0] * d.E[:, None] + bb; c = c * np.divide(((d.y / lam)[:, None] @ A)[:, 0] * d.E[:, None], s, out=np.ones_like(s), where=s > 0)
        if i in iterations: yield i, c[:, UP] if A.shape[2] == 125 else c


def outline(d, w, start, amp=(2.5, 1.2)):
    """Boron when the tumour outline is known beforehand (e.g. from MRI): one unknown amplitude for the given shape w (n, 1000) on the smooth background.
    amp: assumed extra uptake of the tumour (mean, spread) in units of normal tissue; the default matches the simulated tumours, (0, 3) expects no extra uptake.
    Returns the map and the boron of the tumour tissue itself (corrected for cells only partly filled with tumour)."""
    K = kernel(1.5, 4., .5); out = []
    for i in range(d.n):
        A = d.bodies[d.body[i]]; b = d.b[i]; KA = K @ A.T; rate = np.maximum(A @ start[i] + b, .5 / d.E[i]); level = np.median(start[i][d.ok[i]]); v = (amp[1] * level) ** 2; u = A @ w[i]; V = np.diag(rate / d.E[i] + (MODEL * rate) ** 2) + A @ KA + BSD ** 2 * np.outer(b, b) + v * np.outer(u, u)
        g = np.linalg.solve(V, d.y[i] / d.E[i] - b - A.sum(1) * C0 - amp[0] * level * u); a = max(amp[0] * level + v * (u @ g), 0); c = C0 + KA @ g + a * w[i]; out.append((np.maximum(c, 0), np.maximum(c + a * (1 - w[i]), 0)))
    return [np.array(q) for q in zip(*out)]


# ---------------------------------------------------------------- Bayesian tumour model (no training)
def spheres(uptake_mass, mass, radii=(1.1, 1.6, 2.2, 3.)):
    """Fraction of each cell covered by a sphere, for centres on a 2 cm grid. Uses only the body outline."""
    d = np.sqrt(((XF[None] - XC[:, None]) ** 2).sum(-1)); keep = np.array([uptake_mass[q < 1].sum() > 2 for q in d])
    return np.concatenate([np.divide(cell_sum(np.clip(r + .5 - d[keep], 0, 1) * uptake_mass), mass, out=np.zeros((keep.sum(), 1000)), where=mass > .5) for r in radii])


def blobs(A, b, E, y, W, c_start, rng, slots=3, sweeps=300, burn=60, p_empty=.55, amp=(2.5, 1.2), hyper=dict(smooth=1.5, length=4., rough=.5), where=None):
    """Gibbs sampler over number, position, size and strength of tumours on a warm, smoothly varying background.

    Poisson noise is replaced by a Gaussian with the fitted variance; background, level and smooth variation are integrated out exactly.
    where: optional weights of the dictionary entries, e.g. a network's opinion of where the tumour is (never zero, so data can overrule it).
    Returns the posterior mean of c, the conditional means of c for each kept tumour configuration (NOT full samples: add the covariance), that remaining covariance,
    and the tumour part of each configuration.
    """
    K = kernel(**hyper); KA = K @ A.T; rate = np.maximum(A @ c_start + b, .5 / E); L = np.linalg.cholesky(np.diag(rate / E + (MODEL * rate) ** 2) + A @ KA + BSD ** 2 * np.outer(b, b)); white = lambda v: np.linalg.solve(L, v)
    level = max(np.median(c_start[A.sum(0) > 0]), 1.); R = white(A @ W.T); r0 = white(y / E - A.sum(1) * C0 - b); h = (R ** 2).sum(0); a0, v = amp[0] * level, (amp[1] * level) ** 2; q = 1 / (h + 1 / v); n = len(W)
    k = [-1] * slots; a = np.zeros(slots); e = r0.copy(); logp0 = np.log(p_empty); logp1 = np.log((1 - p_empty) / n if where is None else (1 - p_empty) * where / where.sum()) - .5 * np.log(1 + v * h) - .5 * a0 ** 2 / v; keep = []
    for t in range(sweeps):
        for s in range(slots):
            if k[s] >= 0: e += a[s] * R[:, k[s]]
            m = (R.T @ e + a0 / v) * q; lp = np.append(logp1 + .5 * m * m / q, logp0); lp -= lp.max(); cum = np.cumsum(np.exp(lp)); j = int(np.searchsorted(cum, rng.random() * cum[-1]))
            if j < n: k[s] = j; a[s] = max(m[j] + np.sqrt(q[j]) * rng.normal(), 0); e -= a[s] * R[:, j]
            else: k[s] = -1
        if t >= burn and t % 4 == 0: keep.append(sum((a[s] * W[k[s]] for s in range(slots) if k[s] >= 0), np.zeros(1000)))
    B = np.array(keep); gain = KA @ np.linalg.solve(L.T, np.eye(len(y))); S = C0 + gain @ r0 + B - (B @ A.T) @ np.linalg.inv(L).T @ gain.T
    return np.maximum(S.mean(0), 0), S, K - gain @ gain.T, B

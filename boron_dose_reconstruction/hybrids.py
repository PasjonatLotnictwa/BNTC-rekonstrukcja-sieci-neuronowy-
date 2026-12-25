"""Combinations of optimisation and networks, in different orders. All use the same solver, bodies, noise and training data.

uniform      no imaging: the same boron everywhere, fitted to the total count
mlem4        baseline: the 4 cm voxels of v2 with uniform emission, MLEM
mlem4w       control: the same, but emission weighted with the neutron flux inside the voxel (better physics, same algorithm)
mlem2        control: the same algorithm on the 2 cm grid
gp           optimisation only (Poisson likelihood + smooth prior)
literal      denoise counts -> network picks tumour cells -> optimisation on the denoised counts (the original proposal)
literal_raw  the same, but the last step returns to the raw counts
nodenoise    network picks tumour cells -> optimisation, raw counts throughout
post         optimisation -> network
unrolled     optimisation -> network -> optimisation -> network -> optimisation
bayes        Bayesian tumour model, no network
guided       network says where a tumour is likely -> Bayesian tumour model decides from the raw counts
mix          average of unrolled and guided
outline      NOT a competitor: the true tumour outline is given (as if from a perfect MRI contour); shows what knowing the place is worth
"""
import copy
import numpy as np
import torch
import methods as m
from nets import F32, batch, uniform_rate
from train import load
STOPS = dict(mlem4={1e7: 1, 1e8: 4, 1e9: 16, 1e10: 32, 1e12: 32}, mlem4w={1e7: 1, 1e8: 6, 1e9: 32, 1e10: 64, 1e12: 96}, mlem2={1e7: 1, 1e8: 6, 1e9: 32, 1e10: 96, 1e12: 256}); GRID = dict(mlem4='uniform4', mlem4w='weighted4', mlem2='fine2')   # tune.py mlem
PICK = dict(cut=None, shift=2.5, width=.5)       # tune_hybrids.py; cut=None: soft candidate
PICKD = dict(cut=None, shift=2.5, width=.5)
PICKR = dict(cut=None, shift=2.5, width=1.)
BAYES = dict(p_empty=.4)                         # tune.py blobs: flat optimum; .4 keeps the prior chance of 'no tumour' (6%) near the simulated 10%
GUIDE = dict(power=1., p_empty=.4)
MIX = .5                                         # share of unrolled
NAMES = ('uniform', 'mlem4', 'mlem4w', 'mlem2', 'gp', 'literal', 'literal_raw', 'nodenoise', 'post', 'unrolled', 'bayes', 'guided', 'mix', 'outline')


def run(net, d, prior, size=100, denoiser=None):
    """Apply a network to a Data object in batches. Returns numpy arrays; prior = Prior(bodies, dtype=float32)."""
    out = []
    with torch.no_grad():
        for i in np.array_split(np.arange(d.n), max(1, d.n // size)):
            B = batch(d, i); parts = prior.take(B['body'])
            if denoiser is not None: B['y'] = denoiser(B, uniform_rate(parts, B))[0]
            r = net(parts, prior.kdiag, B); out.append([None if v is None else v.double().numpy() for v in r] + [B['y'].double().numpy()])
    return [None if q[0] is None else np.concatenate(q) for q in zip(*out)]


def with_candidate(d, prior, logit, level, cut, shift, width):
    """Optimisation in which candidate cells may rise far above normal tissue and all others may not."""
    p = 1 / (1 + np.exp(-logit)); p = p if cut is None else (p > cut).astype(float); return m.gp(d, prior, m.C0 + p * shift * level[:, None], p * (width * level[:, None]) ** 2 * d.ok)


def guide_weights(W, logit, mass, power): p = 1 / (1 + np.exp(-logit)); w = W * mass; return ((w @ p) / w.sum(1).clip(1e-6) + 1e-3) ** power


def tumour_model(d, W, start, rng, sweeps=300, logit=None, power=1., p_empty=.55, **kw):
    """Bayesian tumour model for every scan of d; logit = a network's opinion, or None."""
    return [m.blobs(d.bodies[d.body[i]], d.b[i], d.E[i], d.y[i], W[d.body[i]], start[i], rng, sweeps=sweeps, p_empty=p_empty, where=None if logit is None else guide_weights(W[d.body[i]], logit[i], d.mass[i], power), **kw) for i in range(d.n)]


class Suite:
    """All methods for one Data object. Returns boron maps and, for the methods that state one, their uncertainty."""
    def __init__(self, folder='models'): self.net = {k: load(f'{folder}/{k}.pt') for k in ('denoise', 'pick', 'pick_denoised', 'post', 'unrolled')}
    def __call__(self, d, W, seed=0, names=NAMES, sweeps=300, truth=None):
        P = m.Prior(d.bodies, m.TUNED); Q = m.Prior(d.bodies, m.HYPER, dtype=F32); out = {}; info = {}; rng = np.random.default_rng(seed); want = set(names) | ({'unrolled', 'guided'} if 'mix' in names else set())
        gp = out['gp'] = m.gp(d, P)
        if 'uniform' in want: out['uniform'] = m.uniform(d)
        for k in GRID:
            if k in want: n = STOPS[k][float(d.E[0])]; out[k] = dict(m.mlem(d, [n], GRID[k]))[n]
        if want & {'literal', 'literal_raw'}:
            logit, level, y = run(self.net['pick_denoised'], d, Q, denoiser=self.net['denoise']); e = copy.copy(d); e.y = y; out['literal'] = with_candidate(e, P, logit, level, **PICKD); out['literal_raw'] = with_candidate(d, P, logit, level, **PICKR)
        if want & {'nodenoise', 'guided'}: logit, level, _ = run(self.net['pick'], d, Q); info['p'] = 1 / (1 + np.exp(-logit)); out['nodenoise'] = with_candidate(d, P, logit, level, **PICK)
        if 'post' in want: out['post'] = run(self.net['post'], d, Q)[0]
        if 'unrolled' in want: r = run(self.net['unrolled'], d, Q); out['unrolled'] = r[0]; info['unrolled'] = r[1:4]
        for k in ('bayes', 'guided'):
            if k in want: info[k] = tumour_model(d, W, gp, rng, sweeps, **(dict(logit=logit, **GUIDE) if k == 'guided' else BAYES)); out[k] = np.array([q[0] for q in info[k]])
        if 'mix' in want: out['mix'] = MIX * out['unrolled'] + (1 - MIX) * out['guided']
        if 'outline' in want: out['outline'], info['outline'] = m.outline(d, truth, gp)
        return {k: out[k] for k in names}, info

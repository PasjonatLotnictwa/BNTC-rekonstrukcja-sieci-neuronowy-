"""Boron dose from measured counts, for one patient (or phantom), with the recommended method.

    from reconstruct import Patient, reconstruct
    p = Patient(A, b, Y, mass, tissue)           # from that patient's own neutron and photon simulation
    r = reconstruct(p, counts, neutrons)          # counts and source neutrons per detector position
    r['dose'], r['dose_sd']                       # Gy per 1e12 source neutrons, 2 cm cells (1000 values)
    r['tumour_probability'], r['no_tumour']       # per cell; and the probability that there is no extra uptake at all
    region_dose(r, cells)                         # mean dose of any region with a 90% interval

Grids: x, y, z from -10 to 10 cm, neutrons enter from +z. 2 cm cells: index = 100 ix + 10 iy + iz (1000 values); 1 cm cells: 400 ix + 20 iy + iz (8000 values).
A swapped or flipped axis cannot be detected here: check the arrays with a point of boron at a known place first.
A wrong neutron number is noticed only if it is wrong by a factor of 10 or more, and too large values not always. Every error in it goes into the dose.

dose = average of two hybrids: (1) optimisation <-> network, (2) network -> Bayesian tumour model. Uncertainty comes from (2).
Run `python reconstruct.py` for a demonstration on a simulated head the networks have never seen.
"""
from dataclasses import dataclass
from pathlib import Path
import warnings
import numpy as np
import methods as m
from cases import SCALE_SD
from hybrids import GUIDE, MIX, run, tumour_model
from nets import F32
from physics import dose_factor
from train import load


@dataclass
class Patient:
    A: np.ndarray          # (positions, 1000) counts per ppm of B-10 per source neutron
    b: np.ndarray          # (positions,) background counts per source neutron
    Y: np.ndarray          # (1000,) boron captures per ppm per ONE source neutron (unit of source neutrons: see physics.py)
    mass: np.ndarray       # (1000,) tissue mass of each 2 cm cell [g]
    tissue: np.ndarray     # (8000,) mass of ALL tissue that takes up boron, on the 1 cm grid. NOT a tumour contour: tumours are searched for everywhere in it
    def __post_init__(s):
        n = len(s.b)
        for k, shape in dict(A=(n, 1000), b=(n,), Y=(1000,), mass=(1000,), tissue=(8000,)).items():
            v = np.asarray(getattr(s, k), float); setattr(s, k, v)
            if v.shape != shape or not np.isfinite(v).all() or v.min() < 0: raise ValueError(f'{k} must be finite, non-negative and of shape {shape}, got {v.shape}')
        if abs(s.tissue.sum() / s.mass.sum() - 1) > .05: raise ValueError('tissue and mass must describe the same tissue: their sums differ by more than 5% (is tissue a tumour contour?)')
        if not 0 < s.Y.sum() < 1: raise ValueError('Y must be captures per ppm per single source neutron (the sum over a head is about 1e-3)')
    @classmethod
    def of(cls, body): return cls(body.A, body.b, body.Y, body.mass, body.massf * (body.uptake > 0))


class _Scan:                                     # one scan in the form the solvers expect
    def __init__(s, p, y, E): s.n = 1; s.body = np.zeros(1, int); s.A = s.bodies = p.A[None]; s.b = p.b[None]; s.E = np.array([float(E)]); s.y = np.asarray(y, float)[None]; s.Y = p.Y[None]; s.mass = p.mass[None]; s.ok = ((p.mass > .5) & (p.Y > 0))[None]; s.gy = dose_factor(p.mass)[None] * s.ok


def reconstruct(p, counts, neutrons, folder=Path(__file__).resolve().parent / 'models', seed=0, sweeps=600):
    counts = np.asarray(counts, float); back = neutrons * p.b.sum()
    if counts.shape != p.b.shape or not np.isfinite(counts).all() or counts.min() < 0 or not neutrons > 0: raise ValueError('counts must be finite, non-negative, one per detector position, and neutrons positive')
    if counts.sum() + 5 * np.sqrt(back) < .5 * back: raise ValueError('fewer than half of the counts expected from the background alone: check counts, neutrons and b')
    d = _Scan(p, counts, neutrons); rng = np.random.default_rng(seed); W = [m.spheres(p.tissue, p.mass)]; start = m.gp(d, m.Prior(d.bodies, m.TUNED)); Q = m.Prior(d.bodies, m.HYPER, dtype=F32); ok = d.ok[0]; g = p.Y * d.gy[0]
    inside = run(load(f'{folder}/unrolled.pt'), d, Q)[0][0]; logit = run(load(f'{folder}/pick.pt'), d, Q)[0]; c, S, C, B = tumour_model(d, W, start, rng, sweeps, logit, **GUIDE)[0]
    draws = S + rng.normal(size=S.shape) @ np.linalg.cholesky(C + 1e-6 * np.eye(1000)).T; samples = draws * g * np.exp(-SCALE_SD * rng.normal(size=(len(S), 1)))      # full posterior draws, neutron-monitor error included
    ppm = (MIX * inside + (1 - MIX) * c) * ok
    if not (np.isfinite(ppm).all() and np.isfinite(samples).all()): raise FloatingPointError('the reconstruction failed (non-finite result); do not use it')
    if ppm @ p.mass / p.mass.sum() > 60: warnings.warn('mean boron above 60 ppm is implausible: check that neutrons is per detector position and in the unit of A and b')
    return dict(dose=ppm * g, dose_sd=samples.std(0), ppm=ppm, tumour_probability=(B > .5 * np.median(c[ok])).mean(0) * ok, no_tumour=float((B.max(1) <= 0).mean()), samples=samples, mass=p.mass * ok)


def region_dose(r, cells):
    """Mean dose of a region (weights or mask over the 1000 cells) and its 90% interval.

    The interval was tested on simulated scans: it held the true dose about as often as stated for regions placed at random, less often for the region the method itself calls
    tumour, and only in about half of the cases for the true tumour contour, where the true dose was usually HIGHER. Do not use it for a contour from MRI or a treatment plan."""
    w = np.asarray(cells, float)
    if w.shape != (1000,) or not (w * r['mass']).sum() > 0: raise ValueError('cells must be 1000 weights or a mask (not cell numbers) that include some tissue')
    w = w * r['mass']
    w = w / w.sum(); return float(r['dose'] @ w), [float(v) for v in np.percentile(r['samples'] @ w, [5, 95])]


def main():
    from cases import Body
    B = Body('head', 7777); rng = np.random.default_rng(3); q = B.case(rng, foci=1, ratio=3.5); E = 1e9; y = rng.poisson(E * (q['sig'] + B.b)); r = reconstruct(Patient.of(B), y, E); true = q['S'] * B.gy
    print('dose map error %.1f%%' % (100 * np.linalg.norm(r['dose'] - true) / np.linalg.norm(true))); print('probability of no tumour %.2f (true: there is one, %.0f g)' % (r['no_tumour'], q['mt'])); found = r['tumour_probability'] > .5 * r['tumour_probability'].max(); w = found * B.mass; v, i = region_dose(r, found)
    print('region found as tumour, %.0f g: mean dose %.2e Gy per 1e12 neutrons, 90%% interval %.2e to %.2e, true %.2e' % (w.sum(), v, *i, true @ w / w.sum()))


if __name__ == '__main__': main()

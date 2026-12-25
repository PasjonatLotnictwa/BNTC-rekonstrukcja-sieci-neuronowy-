"""Fast physics for boron-dose reconstruction: photon rays, two-group neutron diffusion, dose conversion.

Calibrated against the PHITS library in data/response_demo.npz. It lets us make training data and test cases for
arbitrary head shapes in seconds. It is NOT a replacement for Monte Carlo in a patient.

Grids: truth on 1 cm (20^3), reconstruction on 2 cm (10^3), PHITS library on 4 cm (5^3). Rates are per source neutron.

Unit "source neutron": one neutron emitted over a disc of 10 cm radius, as in the PHITS runs. A head irradiated through a smaller aperture receives (r / 10 cm)^2 of them,
so 1e12 source neutrons always mean 3.2e9 neutrons per cm2 at the entrance.
"""
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.stats import qmc
HERE = Path(__file__).resolve().parent; LIB = HERE / 'data'
NF = 20; H = 1.; FINE = np.arange(NF) - 9.5                              # fine cell centres [cm]
XF = np.stack(np.meshgrid(FINE, FINE, FINE, indexing='ij'), -1).reshape(-1, 3)
_g = lambda q: np.repeat(np.arange(5), 4)[q]
_i = np.arange(NF); COARSE = (_g(_i)[:, None, None] * 25 + _g(_i)[None, :, None] * 5 + _g(_i)[None, None, :]).ravel()          # fine cell -> 4 cm library voxel
_h = _i // 2; CELL = (_h[:, None, None] * 100 + _h[None, :, None] * 10 + _h[None, None, :]).ravel()          # fine cell -> 2 cm reconstruction cell
_k = np.arange(10) // 2; UP = (_k[:, None, None] * 25 + _k[None, :, None] * 5 + _k[None, None, :]).ravel()   # 2 cm cell -> 4 cm voxel
MEV = 1.602176634e-13; BRANCH = .937; E_LOCAL = .937 * 2.31 + .063 * 2.79  # MeV of alpha + Li per capture (gamma excluded)
MU_WATER = .0985                                                           # cm^-1, 478 keV
SIGMA_B_PPM = 1e-6 * 6.02214e23 / 10.0129 * 3840e-24                       # cm^-1 per ppm B-10 at 2200 m/s, density 1
SIGMA_A = .0222                                                            # water


def cell_sum(v): return np.stack([np.bincount(CELL, w, 1000) for w in np.atleast_2d(v)]).reshape(*np.shape(v)[:-1], 1000)
def coarse_sum(v): return np.stack([np.bincount(COARSE, w, 125) for w in np.atleast_2d(v)]).reshape(*np.shape(v)[:-1], 125)


def dose_factor(mass_g):
    """Gy per (capture per source neutron) for 1e12 source neutrons; mass of the voxel in grams."""
    return np.divide(E_LOCAL * MEV * 1e12, np.asarray(mass_g) * 1e-3, out=np.zeros(len(mass_g)), where=np.asarray(mass_g) > 0)


class Library125:
    """PHITS library: photon acceptance G (1080 x 125), captures per ppm Y, water background b."""
    def __init__(self):
        with np.load(LIB / 'response_demo.npz') as z:
            self.poses = z['poses']; self.xyz = z['voxels']; self.vol = z['voxel_volume_cm3']; self.b = z['background'][:, 0]; self.b_se = z['background_stderr'][:, 0]
            self.G = z['gamma_efficiency'][..., 0] * BRANCH            # detected photons per CAPTURE (not per gamma)
            self.G_se = z['gamma_efficiency_stderr'][..., 0] * BRANCH
            self.Y = z['gamma_per_ppm'] / BRANCH; self.Y_se = z['gamma_per_ppm_stderr'] / BRANCH    # captures / ppm / neutron
        assert np.allclose(self.xyz, coarse_centres())


def coarse_centres(): return np.stack([np.bincount(COARSE, XF[:, k], 125) / 64 for k in range(3)], 1)


XC = np.stack([np.bincount(CELL, XF[:, k], 1000) / 8 for k in range(3)], 1)                                  # 2 cm cell centres


def cylinder(r=10., half=10.):
    """Fraction of each fine cell inside a cylinder (4x4 sub-points in the plane)."""
    o = (np.arange(4) - 1.5) / 4; f = sum((np.hypot(XF[:, 0] + a, XF[:, 1] + c) <= r) for a in o for c in o) / 16
    return f * (abs(XF[:, 2]) <= half)


def photon_matrix(mu, poses, rays=256, step=.25, entry=11., gap=4.5, seed=0):
    """Detected uncollided 478 keV photons per photon emitted in each fine cell. mu: attenuation per fine cell.

    Rays are sampled backwards from the detector disc through the entrance disc (both radius 1 cm).
    """
    u = qmc.Sobol(4, seed=seed).random(rays); disc = lambda a, b: np.sqrt(a)[:, None] * np.stack([np.cos(2 * np.pi * b), np.sin(2 * np.pi * b)], 1)
    p, q = disc(u[:, 0], u[:, 1]), disc(u[:, 2], u[:, 3])                   # entrance, detector: (tangential, vertical)
    L2 = gap ** 2 + ((p - q) ** 2).sum(1); w = np.pi ** 2 * gap ** 2 / L2 ** 2 / (4 * np.pi) / rays
    s = np.arange(step / 2, 26, step); direc = np.column_stack([-np.full(rays, gap), p - q]) / np.sqrt(L2)[:, None]
    local = np.column_stack([np.full(rays, entry), p])[:, None] + s[None, :, None] * direc[:, None]     # radial, tangential, vertical
    out = np.zeros((len(poses), NF ** 3)); M = np.append(mu, 0.)
    for j, (z, phi, d) in enumerate(poses):
        a = np.deg2rad(phi); r, t, v = local[..., 0], local[..., 1] + d, local[..., 2] + z
        k = np.floor(np.stack([r * np.cos(a) - t * np.sin(a), r * np.sin(a) + t * np.cos(a), v], -1) + 10).astype(int)
        ok = ((k >= 0) & (k < NF)).all(-1); idx = np.where(ok, k[..., 0] * NF * NF + k[..., 1] * NF + k[..., 2], NF ** 3)
        m = M[idx]; tau = np.cumsum(m, 1) * step - m * step / 2
        out[j] = np.bincount(idx.ravel(), (w[:, None] * np.exp(-tau) * step).ravel(), NF ** 3 + 1)[:-1]
    return out / H ** 3


class Neutrons:
    """Beam from +z, one slowing-down group and one thermal group, vacuum outside the body."""
    # D1, removal, D2 [cm, 1/cm, cm], beam attenuation [1/cm], epithermal share of 1/v captures, scale: fitted by calibrate()
    P = json.loads((HERE / 'neutron_model.json').read_text()) if (HERE / 'neutron_model.json').exists() else None

    def __init__(self, density, P=None, beam_radius=10.):
        self.p = P or self.P; self.rho = density; self.inside = density > .3; self.n = int(self.inside.sum()); self.index = -np.ones(NF ** 3, int); self.index[self.inside] = np.arange(self.n)
        r = density.reshape(NF, NF, NF); depth = np.cumsum(r[:, :, ::-1], 2)[:, :, ::-1] - r / 2; s = self.p['beam']
        self.q = (r * s * np.exp(-s * depth)).ravel()[self.inside] * (np.hypot(XF[:, 0], XF[:, 1]) <= beam_radius)[self.inside]
        self.L1 = self.operator(self.p['D1'], self.p['R1'] * density); self.phi1 = sla.spsolve(self.L1, self.q)
        self.base = self.operator(self.p['D2'], SIGMA_A * density)

    def operator(self, D, absorb):
        D = D / np.maximum(self.rho, .3); I = self.index.reshape(NF, NF, NF); Dc = D.reshape(NF, NF, NF); diag = np.zeros(self.n); rows, cols, vals = [], [], []
        for ax in range(3):
            a, b = [np.take(I, range(*q), ax).ravel() for q in ((0, NF - 1), (1, NF))]; da, db = [np.take(Dc, range(*q), ax).ravel() for q in ((0, NF - 1), (1, NF))]
            both = (a >= 0) & (b >= 0); g = 2 * da * db / (da + db) / H ** 2
            rows += [a[both], b[both]]; cols += [b[both], a[both]]; vals += [-g[both]] * 2; np.add.at(diag, a[both], g[both]); np.add.at(diag, b[both], g[both])
            leak = lambda d: 1 / (H * (H / (2 * d) + 2))                    # vacuum: J = phi/2 at the surface
            for x, d, o in ((a, da, b), (b, db, a)): m = (x >= 0) & (o < 0); np.add.at(diag, x[m], leak(d[m]))
            for x, d in ((np.take(I, 0, ax).ravel(), np.take(Dc, 0, ax).ravel()), (np.take(I, NF - 1, ax).ravel(), np.take(Dc, NF - 1, ax).ravel())): m = x >= 0; np.add.at(diag, x[m], leak(d[m]))
        k = np.arange(self.n); A = sp.csc_matrix((np.concatenate(vals + [diag + absorb[self.inside]]), (np.concatenate(rows + [k]), np.concatenate(cols + [k]))), shape=(self.n,) * 2)
        return A

    def flux(self, boron_ppm=None):
        """2200 m/s equivalent flux per source neutron in each fine cell; boron absorbs neutrons (flux depression)."""
        src = self.p['R1'] * self.phi1 * self.rho[self.inside]
        if not hasattr(self, 'th0'): self.th0 = sla.spsolve(self.base, src)
        th = self.th0
        if boron_ppm is not None:
            A = (self.base + sp.diags((SIGMA_B_PPM * boron_ppm * self.rho)[self.inside])).tocsr(); d = A.diagonal()
            th, bad = sla.cg(A, src, x0=th, rtol=1e-6, M=sp.diags(1 / d)); assert bad == 0
        out = np.zeros(NF ** 3); out[self.inside] = self.p['scale'] * (th + self.p['epi'] * self.phi1); return out

    def captures(self, boron_ppm, flux=None): return SIGMA_B_PPM * boron_ppm * self.rho * H ** 3 * (self.flux(boron_ppm) if flux is None else flux)

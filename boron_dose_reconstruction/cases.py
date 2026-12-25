"""Bodies (PHITS cylinder or random heads), boron maps on a 1 cm grid, and simulated scans.

What the reconstruction knows: matrix A [counts / ppm / neutron], background b, captures per ppm Y, voxel masses.
What it does not know: boron inside voxels (1 cm detail), flux depression by boron, errors of scale, background and flux tilt.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from physics import *
STEPS = 160
SCALE_SD, BACK_SD, TILT_SD = .03, .10, .10      # assumed: neutron monitor, background level, flux tilt over 8 cm of depth
MC_SD = .05                                      # assumed Monte Carlo noise of a patient's own simulated matrix


def positions(poses):
    """160 of the 1080 (z, angle, offset) detector positions, spread evenly over all heights, angles and offsets.

    An earlier version picked them greedily for the smallest variance of the dose. It put all of them at z = 0, 4 and 8 cm, where the dose is high,
    and none below the centre, so deep tumours were hardly seen (tumour error 33 % instead of about 12 % in the comparison that led to this rule).
    """
    k = [np.searchsorted(np.unique(poses[:, j]), poses[:, j]) for j in range(3)]; turn = (k[2] + 2 * k[1] + 4 * k[0]) % 7; most = np.flatnonzero(turn == 0); rest = np.flatnonzero(turn == 3)
    n = STEPS - len(most); return np.sort(np.r_[most, rest[np.linspace(0, len(rest) - 1, n + 2)[1:-1].astype(int)]])


class Body:
    def __init__(self, kind, seed=0, poses=None, wrong=False):           # wrong: same patient, but outline +3%, shifted 3 mm, bone too light
        self.kind = kind; lib = Library125(); rng = np.random.default_rng([seed, 5]); self.lib = lib
        if kind == 'cylinder': f = cylinder(); self.rho = f; mu = MU_WATER * f; self.uptake = f; beam = 10.
        else:
            ax = rng.uniform([6.8, 7.8, 7.8], [8.6, 9.6, 9.6]); t = rng.uniform(.5, .9); c = np.array([0, 0, rng.uniform(-.3, .3)]) + (np.array([.3, 0, 0]) if wrong else 0); ax = ax * (1.03 if wrong else 1); o = (np.arange(3) - 1) / 3; sub = np.stack(np.meshgrid(o, o, o), -1).reshape(-1, 3)
            inside = lambda a: np.mean([(((XF + s - c) / a) ** 2).sum(1) <= 1 for s in sub], 0); head = inside(ax); self.uptake = inside(ax - t); bone = head - self.uptake
            self.rho = 1.04 * self.uptake + (1.45 if wrong else 1.6) * bone; mu = MU_WATER * (1.04 * self.uptake + 1.55 * bone); beam = rng.uniform(6, 10)
        self.n = Neutrons(self.rho, beam_radius=beam); self.flux0 = self.n.flux(); water = Neutrons(cylinder()) if kind != 'cylinder' else self.n; f0 = water.flux()
        if poses is None: poses = positions(lib.poses)
        self.poses = poses; use, back = np.unique(poses, return_inverse=True); G = photon_matrix(mu, lib.poses[use]) * BRANCH
        self.massf = self.rho * H ** 3; cap = SIGMA_B_PPM * self.massf * self.flux0 * (self.uptake > 0)     # captures per ppm in fine cells
        if kind == 'cylinder':                                                                      # anchor both fast models to PHITS
            cap = cap * (lib.Y / coarse_sum(cap))[COARSE]; self.fluxfix = (lib.Y / coarse_sum(SIGMA_B_PPM * self.massf * self.flux0))[COARSE]; f = self.rho
            Gc = coarse_sum(G * f) / coarse_sum(f); G = G * np.clip(np.divide(lib.G[use], Gc, out=np.ones_like(Gc), where=Gc > 0), .3, 3)[:, COARSE]; b = lib.b[use]
        else:
            self.fluxfix = 1.; Gw = photon_matrix(MU_WATER * cylinder(), lib.poses[use]); hyd = lambda g, r, p: g @ (r * p); b = lib.b[use] * hyd(G / BRANCH, self.rho, self.flux0) / hyd(Gw, cylinder(), f0)
        self.Gf = G[back].astype(np.float32); self.b = b[back]; tissue = self.massf * (self.uptake > 0); self.absorb0 = self.rho * self.flux0
        # Reconstruction model on 2 cm cells: photon acceptance weighted with the flux inside each cell.
        self.mass = cell_sum(tissue); self.Y = cell_sum(cap); self.ok = (self.mass > .5) & (self.Y > 0); self.gy = dose_factor(self.mass) * self.ok   # Gy per capture, 1e12 neutrons
        self.A = (cell_sum(G * cap) * (1 + MC_SD * rng.normal(size=(len(use), 1000))))[back] * self.ok
        # Baseline model: 4 cm voxels that emit uniformly (the library itself for the cylinder).
        self.mass4 = coarse_sum(tissue); self.Y4 = coarse_sum(cap); self.A4 = ((lib.G[use] if kind == 'cylinder' else np.divide(coarse_sum(G * tissue), self.mass4, out=np.zeros((len(use), 125)), where=self.mass4 > 5)) * self.Y4)[back]

    def boron(self, rng, foci=None, ratio=None, level=None, radius=None, irregular=False, at=None):
        """Normal tissue 5-15 ppm with smooth 15% variation; tumours = ellipsoids 2-5 times normal, some with a poor core.
        at: centre of the tumour [cm] instead of a random one. Returns boron, tumour fraction and (where there is tumour) the boron of the tumour tissue itself, on the 1 cm grid."""
        level = rng.uniform(5, 15) if level is None else level; g = gaussian_filter(rng.normal(size=(NF,) * 3), 2.5, mode='nearest').ravel(); c = level * np.exp(.15 * g / g.std())
        k = rng.choice(4, p=[.1, .6, .25, .05]) if foci is None else foci; w = np.zeros(NF ** 3); pure = np.zeros(NF ** 3); cand = np.flatnonzero(self.uptake > .9); o = np.array([-.25, .25]); sub = np.stack(np.meshgrid(o, o, o), -1).reshape(-1, 3)
        for _ in range(k):
            x0 = XF[rng.choice(cand)] if at is None else np.asarray(at, float); r = rng.uniform(1, 3) * np.exp(rng.normal(0, .15, 3)); r = r if radius is None else np.full(3, float(radius)); q = rng.uniform(2, 5) if ratio is None else ratio; f = np.mean([(((XF + s - x0) / r) ** 2).sum(1) <= 1 for s in sub], 0) * (self.uptake > 0)
            if irregular: f = np.max([np.mean([(((XF + s - x0 - o1) / r1) ** 2).sum(1) <= 1 for s in sub], 0) for o1, r1 in zip(rng.normal(0, 1.5, (5, 3)), rng.uniform(.9, 1.8, 5))], 0) * (self.uptake > 0)   # union of five small balls
            if rng.random() < .15 and r.min() > 1.8 and radius is None and not irregular: f = f * (1 - .7 * ((((XF - x0) / (.5 * r)) ** 2).sum(1) <= 1))
            c = np.maximum(c, (1 - f) * c + f * q * level); w = np.maximum(w, f); pure = np.where(f > 0, np.maximum(pure, q * level), pure)
        return c * (self.uptake > 0), w, pure

    def case(self, rng, given=None, **kw):
        """Noise-free truth. Signal and captures are split into a part that a flux tilt multiplies by z/8. given: ready boron maps instead of random ones."""
        c, w, pure = self.boron(rng, **kw) if given is None else given; flux = self.n.flux(c); S = SIGMA_B_PPM * c * self.massf * flux * self.fluxfix; z = XF[:, 2] / 8
        tm = w * self.massf * (self.uptake > 0); t = cell_sum(tm)
        return dict(w=w, Spure=float((SIGMA_B_PPM * pure * self.massf * flux * self.fluxfix * w).sum()), St=float((S * w).sum()), Stz=float((S * z * w).sum()), mt=float(tm.sum()), sig=self.Gf @ S, sigz=self.Gf @ (S * z), S=cell_sum(S), Sz=cell_sum(S * z), tumour=np.divide(t, self.mass, out=np.zeros(1000), where=self.ok), bfac=float((self.rho * flux).sum() / self.absorb0.sum()),
                    ppm=np.divide(cell_sum(c * self.massf), self.mass, out=np.zeros(1000), where=self.ok))


if __name__ == '__main__':
    import time
    for kind, seed in (('cylinder', 0), ('head', 1)):
        t0 = time.time(); B = Body(kind, seed); t1 = time.time(); rng = np.random.default_rng(1); C = [B.case(rng) for _ in range(20)]; t2 = time.time()
        for n, A, Y, g in (('2 cm cells', B.A, B.Y, lambda v: v), ('4 cm uniform emission', B.A4, B.Y4, lambda v: np.bincount(UP, v, 125))): print(kind, n, 'model/true signal %.3f' % np.mean([(A @ np.divide(g(c['S']), Y, out=np.zeros(len(Y)), where=Y > 0)).sum() / c['sig'].sum() for c in C]))
        print(kind, 'setup %.1fs, case %.3fs' % (t1 - t0, (t2 - t1) / 20), 'cells', B.ok.sum(), 'capture drop by boron', np.round(1 - np.array([c['bfac'] for c in C]), 3)[:5], 'dose max %.4f Gy' % max((c['S'] * B.gy).max() for c in C))

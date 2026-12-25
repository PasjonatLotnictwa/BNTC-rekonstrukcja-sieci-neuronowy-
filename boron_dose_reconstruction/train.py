"""Train one learned part on simulated heads (never on the PHITS cylinder or on validation/test heads).

  python train.py DATADIR {unrolled,post,pick,denoise,pick_denoised} OUT.pt [--steps 2500] [--start general.pt --data one_patient.npz]
Noise, exposure (10^6.7..10^10.3 per position) and hidden errors are drawn anew for every batch.
"""
import argparse, time
import numpy as np
import torch
from cases import BACK_SD, SCALE_SD, TILT_SD
from methods import Prior
from nets import F32, Denoise, Pick, Unrolled, uniform_rate
torch.set_default_dtype(torch.float32)


class Stream:
    def __init__(self, path, seed, span=(6.7, 12.3), device='cpu'):
        with np.load(path) as f: self.z = {k: torch.as_tensor(f[k], dtype=F32, device=device) for k in f if k not in ('seeds', 'A4', 'Y4', 'mass4', 'ppm', 'St', 'Stz', 'mt')}; self.dev = device
        self.nb, self.nc = self.z['sig'].shape[:2]; self.rng = np.random.default_rng(seed); self.span = span; self.prior = Prior(self.z.pop('A'), dtype=F32, device=device)
    def batch(self, n):
        r = self.rng; z = self.z; b, c = r.integers(self.nb, size=n), r.integers(self.nc, size=n); s, k, t = [torch.as_tensor(v, dtype=F32, device=self.dev)[:, None] for v in r.normal(size=(3, n))]; E = torch.as_tensor(10 ** r.uniform(*self.span, n), dtype=F32, device=self.dev)
        lam = E[:, None] * (torch.exp(SCALE_SD * s) * (z['sig'][b, c] + TILT_SD * t * z['sigz'][b, c]) + torch.exp(BACK_SD * k) * z['bfac'][b, c][:, None] * z['b'][b])
        B = {q: z[q][b] for q in ('b', 'Y', 'mass', 'ok', 'gy')}; B['eff'] = torch.where(B['Y'] > 0, (z['S'][b, c] + TILT_SD * t * z['Sz'][b, c]) / B['Y'].clamp(min=1e-30), torch.zeros_like(B['Y'])) * B['ok']; B.update(E=E, y=torch.as_tensor(r.poisson(lam.clamp(min=0).cpu().double().numpy()), dtype=F32, device=self.dev), lam=lam, body=b, tumour=z['tumour'][b, c] * B['ok']); return B, self.prior.take(b), self.prior.kdiag


def weight(B): w = B['ok'] * B['mass'] * (.3 + B['Y'] / B['Y'].amax(1, keepdim=True)); return w / w.sum(1, keepdim=True)   # independent of the truth: the optimum is the posterior mean


def loss_of(kind, net, B, parts, kdiag, denoiser=None):
    if kind == 'denoise': _, z = net(B, uniform_rate(parts, B)); return ((z - 2 * torch.sqrt(B['lam'] + .375)) ** 2).mean()
    if denoiser is not None:
        with torch.no_grad(): B = {**B, 'y': denoiser(B, uniform_rate(parts, B))[0]}
    w = weight(B)
    if kind.startswith('pick'): p, _ = net(parts, kdiag, B); return (w * nn_bce(p, B['tumour'].clamp(0, 1))).sum(1).mean()
    c, sd, m, extra = net(parts, kdiag, B); level = (B['eff'] * w).sum(1, keepdim=True).clamp(min=1.); e = ((c - B['eff']) / level) ** 2;   # eff: the boron value that gives the right dose, flux depression included
    loss = (w * e).sum(1).mean()
    if sd is not None: s = sd / level; loss = loss + .02 * (w * (e.detach() / s ** 2 / 2 + torch.log(s))).sum(1).mean()
    return loss


def nn_bce(p, t): return torch.nn.functional.binary_cross_entropy_with_logits(p, t, reduction='none')
def make(kind): return {'unrolled': lambda: Unrolled(2, 'solve'), 'post': lambda: Unrolled(1, 'net'), 'pick': Pick, 'pick_denoised': Pick, 'denoise': Denoise}[kind]()
def load(path): f = torch.load(path, weights_only=True); net = make(f['kind']); net.load_state_dict(f['state']); return net.eval()


def fit(kind, stream, steps, batch, lr, start=None, denoiser=None, log=None):
    torch.manual_seed(1); net = make(kind)
    if start is not None: net.load_state_dict(start)
    net.to(stream.dev)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1); t0 = time.time(); run = []
    for i in range(steps):
        l = loss_of(kind, net, *stream.batch(batch), denoiser); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step(); run.append(l.detach())
        if log and (i + 1) % log == 0: print(f'{kind} {i + 1}/{steps} loss {torch.stack(run[-log:]).mean().item():.5f} {time.time() - t0:.0f}s', flush=True)
    return net.to('cpu')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('data'); p.add_argument('kind'); p.add_argument('out'); p.add_argument('--steps', type=int, default=2500); p.add_argument('--batch', type=int, default=48); p.add_argument('--lr', type=float, default=2e-3); p.add_argument('--denoiser'); p.add_argument('--device', default='cpu'); p.add_argument('--start', help='continue from this network'); p.add_argument('--span', type=float, nargs=2, default=(6.7, 12.3), help='log10 of the exposures [source neutrons per position]'); a = p.parse_args()
    torch.set_num_threads(1); net = fit(a.kind, Stream(f'{a.data}/train.npz', 1, a.span, a.device), a.steps, a.batch, a.lr, start=torch.load(a.start, weights_only=True)['state'] if a.start else None, denoiser=load(a.denoiser).to(a.device) if a.denoiser else None, log=100); torch.save(dict(kind=a.kind, state=net.state_dict(), steps=a.steps), a.out)


if __name__ == '__main__': main()

"""Example shots: self-referenced light minus the ensemble mean (0.2 ms boxcar) with the true vortex count overlaid.
Usage: steps24_examples.py [COND=R1.8] [L=24]  -> RUNS/boxscan/steps24/ex_L{L}_{COND}.png"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from steps24_load import load
cond = sys.argv[1] if len(sys.argv) > 1 else 'R1.8'; L = int(sys.argv[2]) if len(sys.argv) > 2 else 24
OUT = f"{RUNS}/boxscan/steps24"; os.makedirs(OUT, exist_ok=True)
r = load(cond, L=L); A = np.array([x['a'] for x in r]); t = np.arange(A.shape[1]) * 1e-3
ref = np.array([x['a0'][-1000:].mean() for x in r]); An = A / ref[:, None] * ref.mean(); Rs = uniform_filter1d(An - An.mean(0), 200, axis=1)
seeds = [i for i in (0, 1, 3, 6, 7, 9) if i < len(r)]
fig, ax = plt.subplots(len(seeds), 1, figsize=(10, 2.3 * len(seeds)), sharex=True)
for a, i in zip(np.atleast_1d(ax), seeds):
    x = r[i]; a.plot(t, Rs[i], lw=.8, color='k'); a.set_ylabel('light − mean\n(photons)')
    b = a.twinx(); b.step(x['tv'] * 1e3, x['nv'], where='post', color='C3', lw=1.2); b.set_ylabel('vortices (truth)', color='C3'); b.set_ylim(-0.5, 15); a.set_xlim(2, t[-1])
    for e in np.where(np.diff(x['nv']) < 0)[0]:
        if x['tv'][e + 1] * 1e3 > 4: a.axvline(x['tv'][e + 1] * 1e3, color='C3', alpha=.25, lw=3)
    lo, hi = np.percentile(Rs[i, 4000:], [1, 99]); a.set_ylim(lo - 5, hi + 5); a.set_title(f'seed {x["seed"]}', fontsize=9, loc='left')
np.atleast_1d(ax)[-1].set_xlabel('time after start of ramp-down (ms)')
fig.suptitle(f'{L} µm box, {cond}: light residual vs true vortex count; shaded = vortex lost'); fig.tight_layout(); fig.savefig(f"{OUT}/ex_L{L}_{cond}.png", dpi=90)
print("residual std (0.2 ms smoothed, t>7 ms):", Rs[:, 7000:].std())

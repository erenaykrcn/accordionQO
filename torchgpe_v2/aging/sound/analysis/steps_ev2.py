"""Single vortex-loss steps in the light, with the ensemble-mean light subtracted. Usage: steps_ev2.py ROOTGLOB RAMP_MS"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, AGING, PY, HERE
import sys, glob, h5py, numpy as np
from scipy.ndimage import median_filter
root, R = sys.argv[1], float(sys.argv[2]); rate = 131.9e-3
rng = np.random.default_rng(0); runs = []
for p in sorted(glob.glob(root)):
    with h5py.File(p) as f:
        runs.append((np.abs(f["cavity/alpha_post_quench"][:]) ** 2, f["monitor/vortices_post_quench"][:], f["monitor/state_times_post_quench"][:] * 1e3))
Lm = np.mean([r[0] for r in runs], 0)
lags = np.arange(-3000, 5001, 250)
res = {}; ctl = {"early": [], "late": []}
def win(y, t0): return y[t0 + 1000:t0 + 2500].mean() - y[t0 - 2000:t0 - 500].mean()
for L, nv, tv in runs:
    dL = L - Lm; m = median_filter(nv, 5, mode="nearest"); d = np.diff(m)
    for i in np.flatnonzero(d < 0):
        drop = -d[i]; t0 = int(round(tv[i + 1] * 1e3))
        if drop > 2 or t0 < (R + 1.0) * 1e3 + 3000 or t0 + 5001 >= len(L): continue
        if np.sum((np.abs(tv[1:] - tv[i + 1]) < 2) & (d != 0)) > 1: continue
        ph = "early" if t0 < 7000 else "late"
        c = rng.poisson(L * rate)  # counted trace at 7%
        res.setdefault((drop, ph), []).append((win(dL, t0), (win(c, t0) - win(Lm * rate, t0)) / rate, dL[t0 + lags]))
    for _ in range(4):
        t0 = int(rng.integers(int((R + 4) * 1e3), len(L) - 5001)); ph = "early" if t0 < 7000 else "late"
        if np.any((np.abs(tv[1:] - t0 / 1e3) < 3) & (d != 0)): continue
        c = rng.poisson(L[t0 - 2000:t0 + 2500] * rate)
        ctl[ph].append((win(dL, t0), (c[3000:4500].mean() - c[:1500].mean()) / rate - (Lm[t0 + 1000:t0 + 2500].mean() - Lm[t0 - 2000:t0 - 500].mean())))
print(root, f"{len(runs)} runs")
for ph in ("early", "late"):
    C = np.array(ctl[ph]); print(f"[{ph}: t {'<' if ph=='early' else '>='} 7 ms]  control n={len(C)}: noiseless std {C[:,0].std():.2f}, counted-7% std {C[:,1].std():.2f} photons")
    for drop in (1, 2):
        if (drop, ph) not in res: continue
        E = res[(drop, ph)]; s = np.array([e[0] for e in E]); sc = np.array([e[1] for e in E]); tr = np.array([e[2] for e in E])
        thr = 2 * C[:, 1].std()
        print(f"   drop {drop} ({'exit' if drop==1 else 'pair'}) n={len(E)}: step noiseless mean {s.mean():+.2f} median {np.median(s):+.2f}; "
              f"counted 7%: mean {sc.mean():+.2f}; resolved (< -2 sigma of counted control) {np.mean(sc < -thr):.0%}; false-positive rate in control {np.mean(C[:,1] < -thr):.1%}")
        print("      triggered mean (ph):", " ".join(f"{l/1e3:+.1f}:{tr[:, lags==l].mean():+.2f}" for l in range(-3000, 5001, 1000)))

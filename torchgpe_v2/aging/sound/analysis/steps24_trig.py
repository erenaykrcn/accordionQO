"""Are single vortex losses visible as steps in the light of the 16 / 24 um box? (They are in the 8 um box: steps_ev2.py.)
Usage: steps24_trig.py [COND=R1.8] [TMIN_MS=7] [L=24]     COND is the folder name under RUNS/boxscan/out/L{L}/ (e.g. R1.8, R0.6, R1.8_V30)
Per shot: light divided by its own pre-quench light (self-referenced), ensemble mean subtracted.
Events: true losses (n_v drops) after TMIN, isolated (no other change within +-1.3 ms), split into -1 and -2.
Step = mean light 0.2..1.2 ms after the event - mean 1.2..0.2 ms before. Null: the same at 50 random times per shot.
Detected = step below the 1st percentile of the null (1% false positives).
Output: RUNS/boxscan/steps24/trig_L{L}_{COND}.npz/.png"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from steps24_load import load
cond = sys.argv[1] if len(sys.argv) > 1 else 'R1.8'; tmin = float(sys.argv[2]) if len(sys.argv) > 2 else 7; L = int(sys.argv[3]) if len(sys.argv) > 3 else 24
OUT = f"{RUNS}/boxscan/steps24"; os.makedirs(OUT, exist_ok=True)
r = load(cond, L=L); A = np.array([x['a'] for x in r]); n = A.shape[1]
ref = np.array([x['a0'][-1000:].mean() for x in r]); An = A / ref[:, None] * ref.mean(); R = An - An.mean(0)
W, g = 1000, 200
def step(i, k): return R[i, k + g:k + g + W].mean() - R[i, k - g - W:k - g].mean()
ev = {1: [], 2: []}; trace = {1: [], 2: []}
for i, x in enumerate(r):
    nv = x['nv']; tv = x['tv'] * 1e3
    for j in range(len(nv) - 1):
        d = nv[j] - nv[j + 1]
        if d <= 0: continue
        k = int(round(tv[j + 1] * 1e3))
        if tv[j + 1] < tmin or k + g + W > n or k - g - W < 0: continue
        jj = np.where(np.abs(tv - tv[j + 1]) < 1.3)[0]; ch = np.diff(nv[max(jj[0] - 1, 0):jj[-1] + 1])
        if np.count_nonzero(ch) != 1: continue
        dd = min(d, 2); ev[dd].append(step(i, k)); trace[dd].append(R[i, k - 3000:k + 3000] if k + 3000 <= n and k >= 3000 else None)
rng = np.random.default_rng(0)
null = np.array([step(i, k) for i in range(len(r)) for k in rng.integers(int(tmin * 1e3) + W + g, n - W - g, 50)]); thr = np.percentile(null, 1)
print(f"L{L} {cond}: {len(r)} shots, null std {null.std():.2f} photons, 1% threshold {thr:.2f}")
for d in (1, 2):
    e = np.array(ev[d])
    if len(e): print(f"  -{d}: n={len(e)} mean step {e.mean():.2f} ± {e.std()/np.sqrt(len(e)):.2f}  detected at 1% FP {np.mean(e < thr)*100:.0f}%")
np.savez(f"{OUT}/trig_L{L}_{cond}.npz", null=null, e1=ev[1], e2=ev[2], thr=thr)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); tt = np.arange(-3000, 3000) * 1e-3
for d, c in ((1, 'C0'), (2, 'C3')):
    T = [q for q in trace[d] if q is not None]
    if T: ax[0].plot(tt, np.mean(T, 0), c, label=f'{d} vortex lost (n={len(T)})')
ax[0].axvline(0, color='gray', lw=.5); ax[0].set_xlabel('time from true loss (ms)'); ax[0].set_ylabel('light − ensemble mean (photons)'); ax[0].legend(); ax[0].set_title('event-averaged light')
b = np.linspace(-20, 20, 61); ax[1].hist(null, b, density=True, color='gray', alpha=.5, label='random times')
for d, c in ((1, 'C0'), (2, 'C3')):
    if len(ev[d]): ax[1].hist(ev[d], b, density=True, histtype='step', color=c, lw=2, label=f'−{d} events')
ax[1].axvline(thr, ls='--', color='k', lw=.8); ax[1].set_xlabel('step (photons)'); ax[1].legend(fontsize=8); ax[1].set_title('single-shot step size')
fig.suptitle(f'{L} µm, {cond}, isolated loss events after {tmin} ms'); fig.tight_layout(); fig.savefig(f"{OUT}/trig_L{L}_{cond}.png", dpi=90)

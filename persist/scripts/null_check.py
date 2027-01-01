"""Are late light steps vortex losses or slow drift?  usage: null_check.py COND   (single thread, one condition per process)
1. drift of the ensemble-mean light; 2. late steps in runs that are vortex-free from 3.5 ms on (should be none);
3. the same detector after subtracting the mean light of the OTHER runs (leave-one-out), which removes the common drift."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, numpy as np, detect as d
from scipy.ndimage import median_filter
c = sys.argv[1]; R = d.load(c)
Y = np.array([d.clean(r["light"]) for r in R]); S = Y.sum(0); n = Y.shape[1]; i0, i1 = int(d.F0 * n), int(d.F1 * n)
K = np.array([median_filter(r["nv"].astype(int), 11, mode="nearest") for r in R]); tv = R[0]["tv"]
free = (K[:, tv >= 3.5] == 0).all(1)
m = lambda Z, a, b: Z[:, int(a * 1e3):int(b * 1e3)].mean()
out = [f"{c}: {len(R)} runs, mean light 4-5 ms {m(Y,4,5):.1f} -> 9.5-10.5 ms {m(Y,9.5,10.5):.1f}; vortex-free runs only {m(Y[free],4,5):.1f} -> {m(Y[free],9.5,10.5):.1f} ({free.sum()} runs)"]
for name, res in (("notebook light", Y), ("minus mean of other runs", Y - (S - Y) / (len(Y) - 1))):
    last = []
    for y in res:
        b, lv = d.merge(*d.plateau_bounds(y[i0:i1]), 1.5); dn = [i0 * 1e-3 + q * d.BIN for i, q in enumerate(b[1:-1]) if lv[i + 1] < lv[i]]
        last.append(dn[-1] if dn else np.nan)
    last = np.array(last); near = []
    for k, t in zip(K, last):
        if np.isfinite(t): ev = tv[1:][np.diff(k) < 0]; near.append(len(ev) > 0 and np.abs(ev - t).min() <= .5)
    x = last[np.isfinite(last)]
    out.append(f"   {name:25s}: runs with a step {100*len(x)/len(last):.0f}%, last step {x.mean():.2f} sd {x.std(ddof=1):.2f} ms, within 0.5 ms of a true loss {100*np.mean(near):.0f}%; "
               f"vortex-free runs with a step after 4.5 ms: {100*np.mean(last[free] > 4.5):.0f}%")
print("\n".join(out))

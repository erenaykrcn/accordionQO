"""Persistence from the time the light settles at its final level, for several filters.   usage: persist_kappa.py COND
Rule and survival function: the user's aging/persist_.py (first entry into final level +- 3 sigma, stays >= 2 ms),
final level per run. COND = a folder of runs/main, or "long" = the earlier 25 ms runs (runs/long, rate 3.8).
Filters
  med1       1 ms median of the raw light (the user's standard)
  med1_7pc   same after photon counting at 7 % detection (rate scales with kappa)
  clean1     two oscillations removed (notebook), then 1 ms median
  clean.5    same with a 0.5 ms median
  avg1       oscillations removed, 1 ms moving average
  floor1     clean1 minus the common drift, taken as the 20 % quantile of the light over runs at each time (the light
             of a run without vortices is the lowest), so that no simulation truth is used
  reach1/3   first crossing of the final level, 1 ms (clean) / 3 ms (raw) median; reachfl = reach1, drift-corrected
  step       notebook plateau fit, last downward jump >= 1.5 photons
  stepfloor  same on the drift-corrected light
  true       last persistent vortex loss in the simulation"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, glob, pickle, contextlib, io, numpy as np, h5py, detect as d
import matplotlib; matplotlib.use("Agg")
import paths
from torchgpe_v2.aging.persist_ import run_persistence, survival, fit_power_law
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.stats import spearmanr
DS, TMIN = 10, 2.5; c = sys.argv[1]; rng = np.random.default_rng(0)
if c == "long":
    R = []
    for p in sorted(glob.glob(f"{paths.LONG}/s*/*.hdf5"))[:300]:
        with h5py.File(p) as f:
            a = f["cavity/alpha_post_quench"][:]
            R.append(dict(light=np.abs(a.reshape(len(a), -1)[:, 0])**2, nv=f["monitor/vortices_post_quench"][:],
                          tv=f["monitor/state_times_post_quench"][:] * 1e3))
else: R = d.load(c)
kap = float(c[1:]) if c[1:].isdigit() else 150.0
L = np.array([r["light"] for r in R], float); Y = np.array([d.clean(x) for x in L]); n = L.shape[1]
ds = lambda Z: Z[:, :n // DS * DS].reshape(len(Z), -1, DS).mean(2)
t = (np.arange(n // DS) + .5) * DS * 1e-3; tend = n * 1e-3
M = np.array([median_filter(y, 101, mode="nearest") for y in ds(Y)])            # 1 ms median, oscillations removed
fl = uniform_filter1d(np.quantile(M, .2, axis=0), 101, mode="nearest"); fl1 = np.interp(np.arange(n) * 1e-3, t, fl)
rate = 131.9e-3 * kap / 150; C = rng.poisson(L * rate) / rate

def settle(Z, med, avg=0.0):
    with contextlib.redirect_stdout(io.StringIO()):
        P = run_persistence(t, Z, med_ms=med, t_min=TMIN, final_avg_frac=.15, end_mode="run", n_sigma=3, hold_ms=2.0,
                            excluded_as="censor", avg_ms=avg, sigma_min_len_ms=2.0)
    return P["t_last"]

def reach(Z, med):
    """temperature-scan rule (settle_T.py): first time after TMIN that the filtered light crosses its final level
    (mean over the last 20 % of the run, at least 2 ms)"""
    o = []
    for z in Z:
        f = median_filter(z, int(med * 1000 / DS) | 1, mode="mirror"); g = f - z[t >= tend - max(.2 * tend, 2.)].mean()
        i = np.flatnonzero((t >= TMIN) & (np.sign(g) != np.sign(g[np.searchsorted(t, TMIN)]))); o.append(t[i[0]] if len(i) else np.inf)
    return np.array(o)

def step(Z):
    i0, i1 = int(2360), int(.99 * n); o = []
    for y in Z:
        b, lv = d.merge(*d.plateau_bounds(y[i0:i1]), 1.5); dn = [i0 * 1e-3 + q * d.BIN for i, q in enumerate(b[1:-1]) if lv[i + 1] < lv[i]]
        o.append(dn[-1] if dn else TMIN)                     # no step: already settled at the start
    return np.array(o)

def truth(r):
    k = median_filter(r["nv"].astype(int), 11, mode="nearest"); dn = np.flatnonzero(np.diff(k) < 0)
    return r["tv"][dn[-1] + 1] if len(dn) else TMIN

T = {"med1": settle(ds(L), 1.0), "med1_7pc": settle(ds(C), 1.0), "clean1": settle(ds(Y), 1.0), "clean.5": settle(ds(Y), .5),
     "avg1": settle(np.array([uniform_filter1d(y, 101, mode="nearest") for y in ds(Y)]), .05), "floor1": settle(ds(Y - fl1), 1.0),
     "reach1": reach(ds(Y), 1.0), "reach3": reach(ds(L), 3.0), "reachfl": reach(ds(Y - fl1), 1.0),
     "step": step(Y), "stepfloor": step(Y - fl1), "true": np.array([truth(r) for r in R])}
free = np.array([(median_filter(r["nv"].astype(int), 11, mode="nearest")[r["tv"] >= 3.5] == 0).all() for r in R])
grid = np.geomspace(2.5, tend, 150); WIN = ((3., 8.), (4., 8.), (3., 6.)) + (((4., 18.),) if tend > 20 else ())

def theta(x, w):
    S, e = survival(x, grid); return fit_power_law(grid, S, e, w)[0]
def resid(x, w):
    """rms of ln S about a power law and about an exponential, in the window"""
    S, e = survival(x, grid); m = (grid >= w[0]) & (grid <= w[1]) & (S > 0) & (e > 0); W = S[m] / e[m]; o = []
    for u in (np.log(grid[m]), grid[m]): q = np.polyfit(u, np.log(S[m]), 1, w=W); o.append(np.sqrt(np.mean((np.log(S[m]) - np.polyval(q, u))**2)))
    return o
out = {}; print(f"{c}: {len(R)} runs, {tend:.1f} ms, {free.sum()} vortex-free after 3.5 ms")
for k, x in T.items():
    th = []
    for w in WIN:
        bs = [theta(rng.choice(x, len(x)), w) for _ in range(300)]; th.append((theta(x, w), np.nanstd(bs)))
    ok = np.isfinite(x) & np.isfinite(T["true"]); rho = spearmanr(x[ok], T["true"][ok])[0]; rp, re = resid(x, WIN[0])
    fin = x[np.isfinite(x)]; out[k] = dict(t=x, theta=th, rho=rho)
    print(f"  {k:9s} settled at start {100*np.mean(x <= TMIN + .02):3.0f}% never {100*np.mean(~np.isfinite(x)):3.0f}% mean {fin.mean():5.2f} sd {fin.std():4.2f} | theta "
          + "  ".join(f"[{w[0]:g}-{w[1]:g}] {a:.2f}+-{b:.2f}" for w, (a, b) in zip(WIN, th))
          + f" | rho(true) {rho:+.2f} | vortex-free runs settling after 5 ms {100*np.mean(x[free] > 5):3.0f}% | rms power {rp:.3f} exp {re:.3f}")
pickle.dump(dict(out=out, free=free, win=WIN, tend=tend), open(f"{paths.RESULTS}/persist_{c}.pkl", "wb"))

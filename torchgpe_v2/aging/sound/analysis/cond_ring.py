"""Is the phase-locked ringing (sound) damped faster in shots with more vortices? Same ramp & T, shots split by their own vortex number."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, AGING, PY, HERE
import glob, h5py, numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.optimize import curve_fit
B = RUNS + "/tempscan"; sos = butter(4, 2.5e3, fs=1e6, output="sos")
def ring(tau, A, f, td, phi, c0, c1, t1): return A * np.exp(-tau / td) * np.cos(2 * np.pi * f * tau + phi) + c0 + c1 * np.exp(-tau / t1)
def fit(Lm):
    x = np.arange(300, 12000, 20) / 1e3; y = Lm[(x * 1e3).astype(int)]; best = None
    for td0 in (1.5, 4, 8):
        try:
            pp, cv = curve_fit(ring, x, y, p0=[2, 0.55, td0, 0, y[-1], y[0] - y[-1], 1.5], bounds=([0, 0.45, 0.2, -np.pi, -np.inf, -np.inf, 0.05], [np.inf, 0.65, 40, np.pi, np.inf, np.inf, 20]), maxfev=20000)
            r = ((ring(x, *pp) - y) ** 2).mean()
            if best is None or r < best[0]: best = (r, pp, np.sqrt(np.diag(cv)))
        except Exception: pass
    return best[1], best[2]
rng = np.random.default_rng(0)
for R in (0.6, 1.8, 5.4):
    Ls, nv0 = [], []
    for T in (10, 15, 20, 25):
        for s in range(1001, 1151):
            g = glob.glob(f"{B}/out/T{T}/s{s}/*.hdf5" if R == 1.8 else f"{B}/out_r/R{R}/T{T}/s{s}/*.hdf5")
            if not g: continue
            with h5py.File(g[0]) as f:
                a = np.abs(f["cavity/alpha_post_quench"][:]) ** 2; nv = f["monitor/vortices_post_quench"][:]
            i0 = int(round(R * 1e3)); L = a[i0:i0 + 12000]; Ls.append(L / L[6000:12000].mean())   # normalise each shot by its late level
            j = int(round(R * 10)); nv0.append(nv[j:j + 10].mean())   # vortex number in the first 1 ms after the ramp
    Ls = np.array(Ls); nv0 = np.array(nv0); q = np.quantile(nv0, [1/3, 2/3])
    print(f"ramp {R} ms, {len(Ls)} shots")
    for name, k in (("few vortices", nv0 <= q[0]), ("many vortices", nv0 > q[1])):
        p, e = fit(sosfiltfilt(sos, Ls[k].mean(0)))
        bs = []
        for _ in range(100):
            kk = rng.choice(np.flatnonzero(k), k.sum()); bs.append(fit(sosfiltfilt(sos, Ls[kk].mean(0)))[0][2])
        print(f"   {name:14s} (n={k.sum()}, <nv>={nv0[k].mean():.2f}): ringing {p[1]:.3f} kHz, amplitude {p[0]*100:.1f}% , damping {p[2]:.2f} ms (bootstrap {np.std(bs):.2f})", flush=True)

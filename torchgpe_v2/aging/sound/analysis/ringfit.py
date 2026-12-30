"""Frequency of the phase-locked ringing from a damped-sine fit to the shot-averaged light, with bootstrap error over shots.
light(tau) = A exp(-tau/td) cos(2 pi f tau + phi) + c0 + c1 exp(-tau/t1),  tau = 0.3..12 ms after the ramp end.
Usage: ringfit.py "label|glob|ramp_ms" ...   (or no args: the standard set)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import glob, h5py, numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.optimize import curve_fit
sos = butter(4, 2.5e3, fs=1e6, output="sos"); rng = np.random.default_rng(0)
def ring(t, A, f, td, phi, c0, c1, t1): return A * np.exp(-t / td) * np.cos(2 * np.pi * f * t + phi) + c0 + c1 * np.exp(-t / t1)
def fit(m):
    x = np.arange(300, 12000, 10) / 1e3; y = m[(x * 1e3).astype(int)]; y = y / y.mean(); best = None
    for f0 in (0.12, 0.18, 0.25, 0.35, 0.45, 0.55, 0.7, 0.9):
        for td0 in (1.5, 5):
            try:
                p, _ = curve_fit(ring, x, y, p0=[0.02, f0, td0, 0, 1, 0.05, 2], bounds=([0, 0.08, 0.2, -np.pi, -np.inf, -np.inf, 0.05], [np.inf, 3, 40, np.pi, np.inf, np.inf, 30]), maxfev=20000)
                r = ((ring(x, *p) - y) ** 2).mean()
                if best is None or r < best[0]: best = (r, p)
            except Exception: pass
    return best[1]
def load(g, R):
    A = []
    for p in sorted(glob.glob(g))[:150]:
        try:
            with h5py.File(p) as f: a = np.abs(f["cavity/alpha_post_quench"][:]) ** 2
        except Exception: continue
        i0 = int(round(R * 1e3)); A.append(a[i0:i0 + 12100])
    return np.array([x for x in A if len(x) == 12100])
B = RUNS + "/boxscan/out"; T = RUNS + "/tempscan"
std = [f"8um VPl8 R1.8 T20|{T}/out/T20/s*/*.hdf5|1.8", f"8um VPl8 R5.4 T20|{T}/out_r/R5.4/T20/s*/*.hdf5|5.4", f"16um VPl8 R1.8|{B}/L16/R1.8/T20/s*/*.hdf5|1.8",
       f"24um VPh20 VPl8 R1.8|{B}/L24/R1.8_V20/T20/s*/*.hdf5|1.8", f"24um VPh50 VPl8 R1.8|{B}/L24/R1.8/T20/s*/*.hdf5|1.8",
       f"24um VPh50 VPl12 R1.8|{B}/L24/R1.8_Vl12/T20/s*/*.hdf5|1.8"]
for e in (sys.argv[1:] or std):
    lab, g, R = e.split("|"); A = load(g, float(R))
    if len(A) < 5: print(lab, "too few shots"); continue
    p = fit(sosfiltfilt(sos, A.mean(0)))
    bs = [fit(sosfiltfilt(sos, A[rng.integers(0, len(A), len(A))].mean(0)))[1] for _ in range(30)]
    print(f"{lab:28s} n={len(A):3d}: f = {p[1]:.3f} ± {np.std(bs):.3f} kHz, damping {p[2]:.1f} ms, amplitude {p[0]*100:.2f}% of mean light", flush=True)

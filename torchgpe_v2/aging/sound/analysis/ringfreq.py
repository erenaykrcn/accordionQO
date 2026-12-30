"""Frequencies in the light per condition (critique: is the 0.55 kHz ringing sound or the atom-light amplitude mode?).
  phase-locked: peak of the spectrum of the SHOT-AVERAGED light (detrended, tau 0.3-10 ms), 0.15-3 kHz
  random line : peak of the mean per-shot spectrum of (shot - ensemble mean), 1-12 kHz, tau 2-20 ms
Also the light level and the mean light for context. Usage: ringfreq.py  (all existing conditions)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import glob, h5py, numpy as np
from scipy.signal import welch, detrend
def load(g, R, n=None):
    A = []
    for p in sorted(glob.glob(g))[:n]:
        try:
            with h5py.File(p) as f: a = np.abs(f["cavity/alpha_post_quench"][:]) ** 2
        except Exception: continue
        i0 = int(round(R * 1e3)); A.append(a[i0:i0 + 20000])
    m = min(len(x) for x in A); return np.array([x[:m] for x in A])
def peak(fr, P, lo, hi):
    k = (fr >= lo) & (fr <= hi); return fr[k][np.argmax(P[k])]
def analyse(A):
    m = A.mean(0); y = m[300:10000]; y = y - np.polyval(np.polyfit(np.arange(len(y)), y, 3), np.arange(len(y)))
    Y = np.abs(np.fft.rfft(y * np.hanning(len(y)), 2 ** 17)) ** 2; fr = np.fft.rfftfreq(2 ** 17, 1e-6)
    f_pl = peak(fr, Y, 150, 3000)
    D = A - m; P = np.mean([welch(detrend(d[2000:]), fs=1e6, nperseg=2000)[1] for d in D], 0); fw = welch(D[0, 2000:], fs=1e6, nperseg=2000)[0]
    return f_pl, peak(fw, P, 1000, 12000), m[2000:6000].mean()
B = RUNS + "/boxscan/out"; T = RUNS + "/tempscan"
sets = [("8um  VPh50 VPl8  R1.8 T20", f"{T}/out/T20/s*/*.hdf5", 1.8), ("8um  VPh50 VPl8  R5.4 T20", f"{T}/out_r/R5.4/T20/s*/*.hdf5", 5.4),
        ("8um  VPh50 VPl8  R1.8 T10", f"{T}/out/T10/s*/*.hdf5", 1.8),
        ("16um VPh50 VPl8  R1.8", f"{B}/L16/R1.8/T20/s*/*.hdf5", 1.8),
        ("24um VPh12 VPl8  R1.8", f"{B}/L24/R1.8_V12/T20/s*/*.hdf5", 1.8), ("24um VPh20 VPl8  R1.8", f"{B}/L24/R1.8_V20/T20/s*/*.hdf5", 1.8),
        ("24um VPh30 VPl8  R1.8", f"{B}/L24/R1.8_V30/T20/s*/*.hdf5", 1.8), ("24um VPh50 VPl8  R1.8", f"{B}/L24/R1.8/T20/s*/*.hdf5", 1.8),
        ("24um VPh50 VPl8  R0.6", f"{B}/L24/R0.6/T20/s*/*.hdf5", 0.6), ("24um VPh50 VPl12 R1.8", f"{B}/L24/R1.8_Vl12/T20/s*/*.hdf5", 1.8),
        ("24um VPh50 VPl6  R1.8", f"{B}/L24/R1.8_Vl6/T20/s*/*.hdf5", 1.8)]
extra = sys.argv[1:]  # optional "label|glob|ramp"
sets += [tuple(e.split("|")[:2]) + (float(e.split("|")[2]),) for e in extra]
print(f"{'condition':28s} {'shots':>5s} {'phase-locked (kHz)':>19s} {'random line (kHz)':>18s} {'light 2-6 ms (ph)':>18s}")
for lab, g, R in sets:
    A = load(g, R, 150)
    f1, f2, L = analyse(A); print(f"{lab:28s} {len(A):5d} {f1/1e3:19.3f} {f2/1e3:18.2f} {L:18.1f}", flush=True)

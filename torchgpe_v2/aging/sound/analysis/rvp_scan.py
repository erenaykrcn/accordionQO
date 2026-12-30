"""Readout-pump test: --readout_VP 1.5 (standard) vs 0.75 vs 0.3 E_r, kick 0.6, tau 0.5 and 2 ms; and the atom-number test
(unquenched gas, N 77k-89k, readout pump 0.3 and 1.5).
Comparator as in wave_readout.py: |G|^2 averaged over r 1.66-3.99 um in the twin frame at the kick time.
No background subtraction: with kick 0.6 the signal is >= 100x the twin's own light at these tau.
Calibration per readout pump from the unquenched gas (VP_high 1.6, nominal N).  R = counts / (cal |G|^2), 1 = faithful."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import glob, h5py, re, numpy as np
from wave_readout import RW, DX
from wave_overlap import wave_vortex_split
cache = {}; rows = []
def g2(V, s, tau):
    if (V, s, tau) not in cache:
        g = glob.glob(f"{RUNS}/wave/L24_V{V}/truth/s{s}/*.hdf5")
        if not g: cache[(V, s, tau)] = None; return None
        with h5py.File(g[0]) as f:
            t = f["monitor/state_times_post_quench"][:] * 1e3; psi = f["states/post_quench"][np.argmin(abs(t - 1.8 - tau))]
        r, *_, G = wave_vortex_split(psi, DX, box_um=24); k = (r >= RW[0]) & (r <= RW[1])
        cache[(V, s, tau)] = np.mean(abs(G[k]) ** 2)
    return cache[(V, s, tau)]
for p in sorted(glob.glob(f"{RUNS}/wave/L24_V*/k0.6_t*/s*/*.hdf5")):
    m = re.search(r"V([\d.]+(?:_N\d+)?)/k0.6_t([\d.]+)(?:_rvp([\d.]+))?/s(\d+)", p)
    V, tau, rvp, s = m[1], float(m[2]), float(m[3] or 1.5), int(m[4])
    G = g2(V, s, tau)
    if G is None: continue
    with h5py.File(p) as f: cnt = f["readout/photons_expected"][0]
    rows.append((V, tau, rvp, s, cnt, G))
for rvp in sorted({r[2] for r in rows}):
    c = [r[4] / r[5] for r in rows if r[2] == rvp and r[0] == "1.6"]
    if not c: continue
    cal = np.mean(c); print(f"readout pump {rvp}: calibration {cal:.0f} counts per |G|^2 (n={len(c)}, rms {np.std(c)/cal*100:.1f} %)")
    for V in ("12", "20", "50"):
        print(f"   VP_high {V}: " + "  ".join(f"tau {tau}: R {np.mean(q):.2f}[{np.std(q):.2f}]" for tau in (0.5, 2.0)
              if (q := [r[4] / (cal * r[5]) for r in rows if r[2] == rvp and r[0] == V and r[1] == tau])))
    nr = sorted((V, r[4] / r[5]) for r in rows if r[2] == rvp and (V := r[0]).startswith("1.6_N"))
    if nr: print("   unquenched, atom number: " + "  ".join(f"N {V[5:]}: {q:.0f}" for V, q in nr))

"""Self-referenced vortex readout using only what a lab can know (critique: selfnorm.py divides by the simulated N(t)^2).
Variants of the per-shot normalisation, same regression as selfnorm.py (residual of the post-quench level after
removing its linear dependence on the pre-quench level, across shots at fixed time):
  simN    : light / N(t)^2 from the simulation record (selfnorm.py; NOT available in the lab)
  light   : light alone, pre-quench light alone (no atom number at all)
  final   : light / N_final^2, N_final = atom number at the end of the record (one final image); pre-quench light raw
  final_pre: as 'final' and the pre-quench light also / N_final^2
For each: corr(residual, true n_v) at several times, slope, and pooled var vs n_v.
Usage: selfnorm_lab.py [COND:RAMP ...]   (default: the 24 um crossover set; e.g. 1.8_Ns0.03:1.8 for the atom-number-spread runs)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import glob, h5py, numpy as np
taus = np.arange(1, 20.01, 1.0); V = ("simN", "light", "final", "final_pre"); pooled = {v: [] for v in V}
summ = {v: [] for v in V}
CONDS = [(a.split(":")[0], float(a.split(":")[1])) for a in sys.argv[1:]] or [("1.8_V12", 1.8), ("1.8_V20", 1.8), ("1.8_V30", 1.8), ("1.8", 1.8), ("0.6", 0.6)]
for c, R in CONDS:
    rows = []
    for p in sorted(glob.glob(f"{RUNS}/boxscan/out/L24/R{c}/T20/s*/*.hdf5")):
        with h5py.File(p) as f:
            a = np.abs(f["cavity/alpha_post_quench"][:]) ** 2; N = f["monitor/N_post_quench"][:]; b = np.abs(f["cavity/alpha_pump_ramp"][:]) ** 2; Nb = f["monitor/N_pump_ramp"][:]
            nv = f["monitor/vortices_post_quench"][:]; tv = f["monitor/state_times_post_quench"][:] * 1e3
        i0 = int(round(R * 1e3)); idx = [i0 + int(t * 1e3) for t in taus]
        lv = np.array([a[i - 250:i + 250].mean() for i in idx]); pre = b[-500:].mean(); Nf = N[-1000:].mean()
        rows.append(dict(lv=lv, Nt=N[idx], pre=pre, Nb=Nb[-1], Nf=Nf, nv=np.interp(taus, tv - R, nv)))
    NV = np.array([r["nv"] for r in rows])
    for v in V:
        if v == "simN":   LV = np.array([r["lv"] / r["Nt"] ** 2 for r in rows]); PRE = np.array([r["pre"] / r["Nb"] ** 2 for r in rows])
        if v == "light":  LV = np.array([r["lv"] for r in rows]); PRE = np.array([r["pre"] for r in rows])
        if v == "final":  LV = np.array([r["lv"] / r["Nf"] ** 2 for r in rows]); PRE = np.array([r["pre"] for r in rows])
        if v == "final_pre": LV = np.array([r["lv"] / r["Nf"] ** 2 for r in rows]); PRE = np.array([r["pre"] / r["Nf"] ** 2 for r in rows])
        rel = LV / LV.mean(0) - 1; pre = PRE / PRE.mean() - 1
        res = np.array([rel[:, j] - np.polyval(np.polyfit(pre, rel[:, j], 1), pre) for j in range(len(taus))]).T
        cors = np.array([np.corrcoef(res[:, j], NV[:, j])[0, 1] if NV[:, j].std() > 0 else np.nan for j in range(len(taus))])
        summ[v].append((c, np.nanmean(cors[2:]) if np.isfinite(cors[2:]).any() else np.nan, res.std(0)[2:].mean() * 100, rel.std(0)[2:].mean() * 100))
        for j in range(len(taus)): pooled[v].append((NV[:, j].mean(), (res[:, j] ** 2).mean() * 1e4))
    # how much do N and its loss vary between shots?
    Nf = np.array([r["Nf"] for r in rows]); Nb = np.array([r["Nb"] for r in rows])
    print(f"{c:8s}: shot-to-shot std of N before quench {Nb.std()/Nb.mean()*100:.2f}%, of final N {Nf.std()/Nf.mean()*100:.2f}%, of fraction lost {np.std(1-Nf/Nb)*100:.2f} pts")
print("\nmean over t = 3-20 ms of corr(residual, n_v) [residual spread %, raw spread %] per condition:")
for v in V:
    print(f"  {v:9s} " + "  ".join(f"{c}: {r:+.2f} [{s:.2f}, {w:.2f}]" for c, r, s, w in summ[v]))
for v in V:
    X, Y = np.array(pooled[v]).T; a, b = np.polyfit(X, Y, 1)
    print(f"  pooled {v:9s}: var = {b:.4f} + {a:.5f}*nv  (R^2 {1-np.var(Y-(a*X+b))/np.var(Y):.2f})")

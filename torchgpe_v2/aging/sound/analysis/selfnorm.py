"""Remove the inherited (pre-quench) part of each shot's light, then ask whether the residual tracks vortices."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, AGING, PY, HERE
import glob, h5py, numpy as np
taus = np.arange(1, 20.01, 1.0); allrows = []
for c, R in [("1.8_V12", 1.8), ("1.8_V20", 1.8), ("1.8_V30", 1.8), ("1.8", 1.8), ("0.6", 0.6)]:
    LV, PRE, NV = [], [], []
    for p in sorted(glob.glob(f"{RUNS}/boxscan/out/L24/R{c}/T20/s*/*.hdf5")):
        with h5py.File(p) as f:
            a = np.abs(f["cavity/alpha_post_quench"][:]) ** 2; N = f["monitor/N_post_quench"][:]; b = np.abs(f["cavity/alpha_pump_ramp"][:]) ** 2; Nb = f["monitor/N_pump_ramp"][:]
            nv = f["monitor/vortices_post_quench"][:]; tv = f["monitor/state_times_post_quench"][:] * 1e3
        i0 = int(round(R * 1e3))
        LV.append([a[i0 + int(t * 1e3) - 250:i0 + int(t * 1e3) + 250].mean() / N[i0 + int(t * 1e3)] ** 2 for t in taus]); PRE.append(b[-500:].mean() / Nb[-1] ** 2); NV.append(np.interp(taus, tv - R, nv))
    LV, PRE, NV = np.array(LV), np.array(PRE), np.array(NV); rel = LV / LV.mean(0) - 1; pre = PRE / PRE.mean() - 1
    res = np.array([rel[:, j] - np.polyval(np.polyfit(pre, rel[:, j], 1), pre) for j in range(len(taus))]).T     # inherited part removed
    print(f"{c:8s} n={len(LV)}: spread raw {rel.std(0)[[0, 9, 18]].round(4)*100} %  -> residual {res.std(0)[[0, 9, 18]].round(4)*100} %")
    cors = [np.corrcoef(res[:, j], NV[:, j])[0, 1] if NV[:, j].std() > 0 else np.nan for j in range(len(taus))]
    slopes = [np.polyfit(NV[:, j], res[:, j], 1)[0] * 100 if NV[:, j].std() > 0 else np.nan for j in range(len(taus))]
    print(f"          corr(residual, nv) at t=1,4,7,10,13,16,19 ms: " + " ".join(f"{cors[j]:+.2f}" for j in range(0, 19, 3)) + "   slope %/vortex: " + " ".join(f"{slopes[j]:+.3f}" for j in range(0, 19, 3)))
    for j in range(len(taus)): allrows.append((NV[:, j].mean(), (res[:, j] ** 2).mean() * 1e4))
X, Y = np.array(allrows).T; a, b = np.polyfit(X, Y, 1)
print(f"residual variance vs <nv>, pooled: var = {b:.4f} + {a:.5f}*nv  (R^2 {1-np.var(Y-(a*X+b))/np.var(Y):.2f})")

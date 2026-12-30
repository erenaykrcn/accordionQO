"""Vortex readout from the light with lab-accessible references only, leave-one-out cross-validated (no overfitting).
Per time tau: predict the relative light level of a shot from its reference quantities using the OTHER shots (linear
regression), take the prediction error as the residual, correlate with the true n_v.
References: pre = pre-quench light (last 0.5 ms), pre2 = pre^2, pre_slope = light trend over the last 2 ms before the quench,
Nf = atom number from a final image. Usage: selfnorm_cv.py COND:RAMP ..."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import glob, h5py, numpy as np
taus = np.arange(3, 20.01, 1.0)
for arg in sys.argv[1:]:
    c, R = arg.split(":"); R = float(R); rows = []
    for p in sorted(glob.glob(f"{RUNS}/boxscan/out/L24/R{c}/T20/s*/*.hdf5")):
        with h5py.File(p) as f:
            a = np.abs(f["cavity/alpha_post_quench"][:]) ** 2; b = np.abs(f["cavity/alpha_pump_ramp"][:]) ** 2; N = f["monitor/N_post_quench"][:]
            nv = f["monitor/vortices_post_quench"][:]; tv = f["monitor/state_times_post_quench"][:] * 1e3
        i0 = int(round(R * 1e3))
        rows.append(dict(lv=np.array([a[i0 + int(t * 1e3) - 250:i0 + int(t * 1e3) + 250].mean() for t in taus]), pre=b[-500:].mean(),
                         slope=b[-500:].mean() - b[-2000:-1500].mean(), Nf=N[-1000:].mean(), nv=np.interp(taus, tv - R, nv)))
    LV = np.array([r["lv"] for r in rows]); NV = np.array([r["nv"] for r in rows]); rel = np.log(LV / LV.mean(0))
    feats = {"pre": ["pre"], "pre+pre2": ["pre", "pre2"], "pre+Nf": ["pre", "Nf"], "pre+pre2+Nf": ["pre", "pre2", "Nf"], "pre+slope+Nf": ["pre", "slope", "Nf"]}
    base = {"pre": np.log([r["pre"] for r in rows]), "Nf": np.log([r["Nf"] for r in rows]), "slope": np.array([r["slope"] for r in rows]) / np.mean([r["pre"] for r in rows])}
    base["pre2"] = (base["pre"] - base["pre"].mean()) ** 2
    print(f"{c} (n={len(rows)}): corr(residual, n_v) averaged over tau 3-20 ms; residual rms (%)")
    for name, fs in feats.items():
        X = np.c_[np.ones(len(rows)), np.array([base[q] for q in fs]).T]; cors, rms = [], []
        for j in range(len(taus)):
            y = rel[:, j]; res = np.empty(len(y))
            for i in range(len(y)):
                m = np.arange(len(y)) != i; coef = np.linalg.lstsq(X[m], y[m], rcond=None)[0]; res[i] = y[i] - X[i] @ coef
            cors.append(np.corrcoef(res, NV[:, j])[0, 1] if NV[:, j].std() > 0 else np.nan); rms.append(res.std() * 100)
        print(f"   {name:14s} corr {np.nanmean(cors):+.2f}  (tau 3/8/14/20: " + " ".join(f"{cors[k]:+.2f}" for k in (0, 5, 11, 17)) + f")  rms {np.mean(rms):.2f}%")

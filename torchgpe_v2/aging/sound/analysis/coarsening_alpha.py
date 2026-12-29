"""Coarsening with and without cavity order (24 um box, VP_high 50, 1.8 ms ramp).
Vortex number n_v(t) from the in-simulation counter, t = 2..20 ms after the ramp end, for five hold pumps VP_low.
Fit n_v ~ t^-alpha on the shot mean (log-log), error by bootstrap over shots.
VP_low 8, 12: above threshold (cavity order kept, protocol A); 6: near; 4, 1.5: below (protocol B, the 1.5 runs are the kick-readout runs).
Output: RUNS/boxscan/alpha.npy  {name: (alpha, err, mean n_v(t))}."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import glob, h5py, numpy as np
B = RUNS + "/boxscan"; rng = np.random.default_rng(0); taus = np.arange(2, 20.01, 0.5); R = 1.8
sets = [("A VP_low 12 (organized)", f"{B}/out/L24/R1.8_Vl12/T20/s*/*.hdf5"), ("A VP_low 8 (organized)", f"{B}/out/L24/R1.8/T20/s*/*.hdf5"),
        ("VP_low 6 (near threshold)", f"{B}/out/L24/R1.8_Vl6/T20/s*/*.hdf5"), ("VP_low 4 (below)", f"{B}/out/L24/R1.8_Vl4/T20/s*/*.hdf5"),
        ("B VP_low 1.5 (below)", f"{RUNS}/readout/out/L24_V50_k0.2_e4/s*/*.hdf5")]
fit = lambda X: -np.polyfit(np.log(taus), np.log(np.maximum(X.mean(0), 1e-3)), 1)[0]
out = {}
for name, g in sets:
    NV = []
    for p in sorted(glob.glob(g)):
        with h5py.File(p) as f: nv = f["monitor/vortices_post_quench"][:]; tv = f["monitor/state_times_post_quench"][:] * 1e3
        if tv[-1] < R + taus[-1]: continue
        NV.append(np.interp(taus, tv - R, nv))
    NV = np.array(NV); m = NV.mean(0)
    bs = [fit(NV[rng.integers(0, len(NV), len(NV))]) for _ in range(500)]
    out[name] = (fit(NV), np.std(bs), m)
    print(f"{name:26s} n={len(NV):2d}: n_v(2 ms)={m[0]:5.1f}  n_v(20 ms)={m[-1]:5.1f}  alpha={fit(NV):.2f} +- {np.std(bs):.2f}")
np.save(f"{B}/alpha.npy", out, allow_pickle=True)

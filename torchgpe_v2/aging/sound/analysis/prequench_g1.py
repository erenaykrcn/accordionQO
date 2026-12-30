"""Does the deep lattice (VP_high) actually scramble the phase? g1 of the coarse-grained phase field (as box_frames.py)
and vortex number through the whole sequence: thermal state (pump 0), during the 5 ms ramp-up, end of the 1 ms VP_high hold,
and after the ramp-down. 24 um box, VP_low 8, ramp 1.8, seeds with stored frames.
Usage: prequench_g1.py [n_seeds=8]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
sys.argv = [sys.argv[0], "24", "1.8"] + sys.argv[1:2]   # box_frames reads L and R from argv
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 8; sys.argv = sys.argv[:3]
import box_frames as bf, glob, h5py, numpy as np
rb = bf.rb; sel = (rb >= 1.6) & (rb <= 4.0)
for c, V in (("1.8_V12", 12), ("1.8_V20", 20), ("1.8_V30", 30), ("1.8", 50)):
    P = [p for p in sorted(glob.glob(f"{RUNS}/boxscan/out/L24/R{c}/T20/s*/*.hdf5"))]
    res = {}
    n = 0
    for p in P:
        with h5py.File(p) as f:
            if f["states/post_quench"].shape[0] < 10: continue
            S0 = f["states/pump_ramp"]; S1 = f["states/post_quench"]; t1 = f["monitor/state_times_post_quench"][:] * 1e3
            frames = {"pump 0 (thermal)": S0[0], f"ramp-up 2.5 ms": S0[25], "VP_high reached (5 ms)": S0[50], "end of VP_high hold": S0[-1],
                      "ramp end (tau 0)": S1[np.argmin(abs(t1 - 1.8))], "tau 1 ms": S1[np.argmin(abs(t1 - 2.8))], "tau 5 ms": S1[np.argmin(abs(t1 - 6.8))], "tau 18 ms": S1[np.argmin(abs(t1 - 19.8))]}
            for k, s in frames.items():
                nvb, Ei, Ec, ell, prof = bf.frame(s); res.setdefault(k, []).append((prof[sel].mean(), nvb, Ec, Ei))
        n += 1
        if n >= NS: break
    print(f"VP_high {V} ({n} seeds):")
    for k, v in res.items():
        v = np.array(v); print(f"   {k:24s} g1(1.6-4um) {v[:,0].mean():.2f} ± {v[:,0].std()/np.sqrt(len(v)):.2f}   vortices {v[:,1].mean():5.1f}   Ec {v[:,2].mean():.2f}  Ei {v[:,3].mean():.2f}", flush=True)

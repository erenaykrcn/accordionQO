"""Ground truth of the wave response, protocol B (below threshold), from the kick-free twins RUNS/wave/L24_V{V}/truth/s*.
Per frame (every 0.1 ms, t from the start of the ramp down): vortex count, and along the kick diagonals
  |G|^2 (full field overlap, what the kick readout sees), |D|^2 (density overlap, geometry), |C|^2 for the full phase,
  the wave phase (curl-free part of v) and the vortex phase (rest)  -- wave_overlap.wave_vortex_split.
Averaged over r = 1.66-3.99 um (the counting window 0.2-0.48 ms at 8.32 um/ms) and stored as profiles up to 10 um.
Output: RUNS/wave/truth_L24_V{V}.npz.  Usage: wave_truth.py [V ...]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import glob, h5py, numpy as np
from multiprocessing import Pool
from wave_overlap import wave_vortex_split
DX = 28 / 279; RW = (1.66, 3.99)
def one(p):
    with h5py.File(p) as f:
        S = f["states/post_quench"]; t = f["monitor/state_times_post_quench"][:] * 1e3; nv = f["monitor/vortices_post_quench"][:]
        rows = []
        for j in range(len(t)):
            r, Cf, Cw, Cv, D, G = wave_vortex_split(S[j], DX, box_um=24); rows.append(np.array([abs(G) ** 2, abs(D) ** 2, abs(Cf) ** 2, abs(Cw) ** 2, abs(Cv) ** 2]))
    return t, nv, r, np.array(rows)
if __name__ == "__main__":
    for V in (sys.argv[1:] or ["12", "20", "30", "50"]):
        P = sorted(glob.glob(f"{RUNS}/wave/L24_V{V}/truth/s*/*.hdf5"))
        with Pool(12) as pool: out = pool.map(one, P)
        m = min(len(o[0]) for o in out); t = out[0][0][:m]; r = out[0][2]; k = (r >= RW[0]) & (r <= RW[1])
        prof = np.array([o[3][:m] for o in out])                         # seeds x frames x 5 x r
        win = prof[..., k].mean(-1)                                       # seeds x frames x 5
        np.savez(f"{RUNS}/wave/truth_L24_V{V}.npz", t=t, r=r, nv=np.array([o[1][:m] for o in out]), win=win, prof=prof[:, ::5],
                 t_prof=t[::5], seeds=np.array([int(p.split("/s")[-1].split("/")[0]) for p in P]), names=np.array(["G2", "D2", "C2full", "C2wave", "C2vort"]))
        w = win.mean(0); i = [np.argmin(abs(t - x)) for x in (1.8, 2.3, 2.8, 3.3, 3.8, 4.8, 5.8, 7.8, 9.8)]
        print(f"VP_high {V} ({len(P)} seeds): tau  " + " ".join(f"{t[j]-1.8:5.1f}" for j in i))
        for q, name in enumerate(["|G|^2", "|D|^2", "|C|^2 full", "|C|^2 wave", "|C|^2 vortex"]): print(f"   {name:13s}" + " ".join(f"{w[j, q]:5.3f}" for j in i))
        print("   n_v          " + " ".join(f"{np.mean([o[1][j] for o in out]):5.1f}" for j in i), flush=True)

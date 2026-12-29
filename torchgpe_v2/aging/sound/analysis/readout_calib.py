"""Protocol B kick readout: do the detected photons measure the phase coherence g1?
Runs: RUNS/readout/out/L24_V{VP_high}_k0.2_e4 (VP_low 1.5 below threshold, kick 0.2 rad every 4 ms, frames every 0.5 ms).
Truth: g1 of the phase field averaged over r = 1.6-4 um (box_frames.py on the same runs, every frame), interpolated to the readout times.
Light: readout/photons_expected (mean detected counts at 7% in the 0.2-0.48 ms window) and photons_single_shot (Poisson draw).
Steps: 1) box_frames.py per VP_high -> RUNS/readout/frB_V{V}.npz (slow: minutes per condition; skipped if the file exists)
       2) table per condition, linear calibration counts = a*g1^2 + b over all conditions and times -> RUNS/readout/readout_rows.npy
Columns of readout_rows: VP_high, t (ms from quench start), <counts>, err, <g1>, <g1^2>, <n_v>, <single-shot counts>."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, PY, HERE
import glob, h5py, numpy as np, subprocess
D = RUNS + "/readout"; rows = []
for V in (12, 20, 30, 50):
    fr = f"{D}/frB_V{V}.npz"
    if not os.path.exists(fr):
        subprocess.run([PY, f"{HERE}/box_frames.py", "24", "1.8", f"{D}/out/L24_V{V}_k0.2_e4/s*/*.hdf5", fr, "1"], stdout=subprocess.DEVNULL, check=True)
    d = np.load(fr); t = d["t"] + 1.8; rb = d["rb"]; G = d["prof"][:, :, (rb >= 1.6) & (rb <= 4.0)].mean(2)
    P = sorted(glob.glob(f"{D}/out/L24_V{V}_k0.2_e4/s*/*.hdf5")); C, S, Gt, NV = [], [], [], []
    for i, p in enumerate(P):
        with h5py.File(p) as f:
            rt = f["readout/time"][:] * 1e3; C.append(f["readout/photons_expected"][:]); S.append(f["readout/photons_single_shot"][:])
        Gt.append(np.interp(rt, t, G[i])); NV.append(np.interp(rt, t, d["nv"][i]))
    C, S, Gt, NV = map(np.array, (C, S, Gt, NV))
    for j, x in enumerate(rt): rows.append((V, x, C[:, j].mean(), C[:, j].std() / np.sqrt(len(C)), Gt[:, j].mean(), (Gt[:, j] ** 2).mean(), NV[:, j].mean(), S[:, j].mean()))
    print(f"VP_high {V} (n={len(C)}): " + "  ".join(f"t{x:.1f}: counts {C[:, j].mean():5.1f}±{C[:, j].std()/np.sqrt(len(C)):.1f} g1 {Gt[:, j].mean():.2f} nv {NV[:, j].mean():4.1f}" for j, x in enumerate(rt)))
    print(f"      per-shot corr(counts, true g1^2) = {np.corrcoef(C.ravel(), (Gt**2).ravel())[0,1]:.2f};  counts/g1^2 = {np.sum(C)/np.sum(Gt**2):.0f}")
R = np.array(rows); a = np.polyfit(R[:, 5], R[:, 2], 1)
print(f"\nall conditions & times: <counts> = {a[0]:.1f} * <g1^2> + {a[1]:.1f}   (R^2 = {np.corrcoef(R[:,5], R[:,2])[0,1]**2:.2f})")
np.save(f"{D}/readout_rows.npy", R)

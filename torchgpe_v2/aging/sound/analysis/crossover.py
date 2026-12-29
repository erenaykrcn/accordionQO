"""Crossover from wave-dominated to vortex-dominated relaxation in the 24 um box (protocol A: hold at VP_low 8, self-organized).
Truth (frames, seeds with states): vortex number, incompressible / compressible energy, g1(4 um), integral coherence length.
Light (all seeds): phase-locked oscillation of the shot-averaged light (sound) and shot-to-shot spread of the level.
Errors: bootstrap over seeds. Output: crossover.npz and a printed table."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, AGING, PY, HERE
import glob, h5py, numpy as np, subprocess, os
from scipy.signal import butter, sosfiltfilt
B = RUNS + "/boxscan"; 
CONDS = [("1.8_V12", 12, 1.8), ("1.8_V20", 20, 1.8), ("1.8_V30", 30, 1.8), ("1.8", 50, 1.8), ("0.6", 50, 0.6)]
sos = butter(4, 2.5e3, fs=1e6, output="sos"); rng = np.random.default_rng(0)
taus = np.array([0.5, 1, 2, 3, 5, 8, 12, 16, 20])
def boot(x, f, n=300):
    return np.std([f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)], 0)
out = {}
for c, V, R in CONDS:
    subprocess.run([PY, f"{HERE}/box_frames.py", "24", c], stdout=subprocess.DEVNULL, check=True)
    d = np.load(f"{B}/frames_L24_R{c}.npz"); t = d["t"]; rb = d["rb"]
    g4 = d["prof"][:, :, np.argmin(abs(rb - 4))]; lint = (np.clip(d["prof"][:, :, rb <= 10], 0, None) * 0.2).sum(2)
    P = sorted(glob.glob(f"{B}/out/L24/R{c}/T20/s*/*.hdf5")); A = []
    for p in P:
        with h5py.File(p) as f: a = np.abs(f["cavity/alpha_post_quench"][:]) ** 2
        i0 = int(round(R * 1e3)); A.append(a[i0:i0 + 21000])
    A = np.array(A)
    def osc(X, w=(2, 6)):
        m = sosfiltfilt(sos, X.mean(0)); tr = np.convolve(m, np.ones(4001) / 4001, "same")
        return np.std((m / tr - 1)[int(w[0] * 1e3):int(w[1] * 1e3)]) * 100
    lev = np.array([[x[int(s * 1e3) - 250:int(s * 1e3) + 250].mean() for s in taus] for x in A]); rel = lev / lev.mean(0) - 1
    # floor: shot residuals with random signs = finite-shot noise in the mean, no phase-locked part
    Am = A.mean(0); trA = np.convolve(sosfiltfilt(sos, Am), np.ones(4001) / 4001, 'same')
    floor = np.mean([np.std((sosfiltfilt(sos, (rng.choice([-1, 1], len(A))[:, None] * (A - Am)).mean(0)) / trA)[2000:6000]) * 100 for _ in range(20)])
    r = dict(V=V, floor=floor, R=R, n_light=len(A), n_frames=d["nv"].shape[0], t=t,
             nv=d["nv"].mean(0), nv_e=d["nv"].std(0) / np.sqrt(len(d["nv"])), Ei=d["Ei"].mean(0), Ei_e=d["Ei"].std(0) / np.sqrt(len(d["Ei"])),
             Ec=d["Ec"].mean(0), Ec_e=d["Ec"].std(0) / np.sqrt(len(d["Ec"])), g4=g4.mean(0), g4_e=g4.std(0) / np.sqrt(len(g4)), lint=lint.mean(0), lint_e=lint.std(0) / np.sqrt(len(lint)),
             osc=np.array([osc(A, w) for w in ((2, 6), (6, 12), (12, 18))]), osc_e=boot(A, lambda X: np.array([osc(X, w) for w in ((2, 6), (6, 12), (12, 18))]), 100),
             spread=rel.std(0) * 100, spread_e=boot(rel, lambda X: X.std(0) * 100), Lmean=sosfiltfilt(sos, A.mean(0))[::10], lev=lev.mean(0))
    out[c] = r
    k = (t >= 1) & (t <= 6)
    print(f"{c:8s} VP_high {V} ramp {R}: light n={len(A)}, frames n={d['nv'].shape[0]} | t=1-6 ms: <nv>={d['nv'][:, k].mean():5.1f}  <Ei>={d['Ei'][:, k].mean():.2f}  <Ec>={d['Ec'][:, k].mean():.2f}  g1(4um)={g4[:, k].mean():.2f} "
          f"| light: sound osc 2-6 ms {r['osc'][0]:.2f}+-{r['osc_e'][0]:.2f}% (floor {floor:.2f}), spread 3 ms {r['spread'][3]:.2f}+-{r['spread_e'][3]:.2f}%", flush=True)
np.save(f"{B}/crossover.npy", out, allow_pickle=True)

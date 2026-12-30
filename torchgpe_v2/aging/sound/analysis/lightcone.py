"""Light-cone test: after the quench, does the wave coherence at distance r reach its minimum at tau ~ r / (2c)?
Kick-free twins (protocol B), every frame from the ramp end to tau = 4 ms; C_wave(r) and C_full(r) along the kick diagonals.
For each r: time of the first minimum of the seed-averaged |C|^2 (parabolic refinement). Fit tau_min = r / v_front + tau0.
Expected v_front = 2c, c = sqrt(mu/m), mu from the simulated density and g (printed).  Usage: lightcone.py V [nseeds]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import glob, h5py, numpy as np
from multiprocessing import Pool
from wave_overlap import wave_vortex_split
DX = 28 / 279; V = sys.argv[1]; NS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
def one(p):
    with h5py.File(p) as f:
        t = f["monitor/state_times_post_quench"][:] * 1e3; k = np.flatnonzero((t >= 1.75) & (t <= 1.8 + 4.05)); S = f["states/post_quench"]
        out = [wave_vortex_split(S[j], DX, box_um=24) for j in k]
    r = out[0][0]; return t[k] - 1.8, r, np.array([abs(o[2]) ** 2 for o in out]), np.array([abs(o[1]) ** 2 for o in out])
if __name__ == "__main__":
    P = sorted(glob.glob(f"{RUNS}/wave/L24_V{V}/truth/s*/*.hdf5"))[:NS]
    with Pool(12) as pool: res = pool.map(one, P)
    tau, r = res[0][0], res[0][1]; Cw = np.mean([x[2] for x in res], 0); Cf = np.mean([x[3] for x in res], 0)
    np.savez(f"{RUNS}/wave/lightcone_V{V}.npz", tau=tau, r=r, Cw=Cw, Cf=Cf, n=len(res))
    print(f"VP_high {V}, {len(res)} seeds. |C_wave|^2(r, tau): rows r, columns tau (ms)")
    cols = [np.argmin(abs(tau - x)) for x in (0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0)]
    print("   r(um)  " + " ".join(f"{tau[j]:5.1f}" for j in cols))
    rows = []
    for i in range(1, len(r)):
        if r[i] > 9: break
        y = Cw[:, i]; j = np.argmin(y[: np.argmin(abs(tau - 3.0))])      # first-3-ms minimum
        if 0 < j < len(y) - 1:
            d = y[j - 1] - 2 * y[j] + y[j + 1]; jj = j + (0.5 * (y[j - 1] - y[j + 1]) / d if d > 0 else 0)
        else: jj = j
        tm = np.interp(jj, np.arange(len(tau)), tau); rows.append((r[i], tm, y[j]))
        if i % 3 == 0: print(f"   {r[i]:5.2f}  " + " ".join(f"{Cw[j2, i]:5.3f}" for j2 in cols) + f"   min at {tm:.2f} ms")
    R = np.array(rows); k = (R[:, 0] >= 0.5) & (R[:, 0] <= 6)
    a, b = np.polyfit(R[k, 0], R[k, 1], 1)
    print(f"tau_min = r / {1/a:.2f} um/ms + {b:.2f} ms  (fit r 0.5-6 um)  ->  front speed {1/a:.2f} um/ms, i.e. c = {0.5/a:.2f} um/ms if front = 2c")
    hb, m, kB = 1.054571817e-34, 1.443160648e-25, 1.380649e-23
    g = np.sqrt(8 * np.pi) * 500 * 5.29177e-11 / 1e-6          # dimensionless 2D coupling in the code's convention
    for n2 in (90000 * 0.97 / 576,):
        mu = g * n2 * 1e12 * hb ** 2 / m; print(f"Bogoliubov: n = {n2:.0f}/um^2, mu = {mu/kB*1e9:.0f} nK, c = sqrt(mu/m) = {np.sqrt(mu/m)*1e3:.2f} um/ms, 2c = {2*np.sqrt(mu/m)*1e3:.2f} um/ms")

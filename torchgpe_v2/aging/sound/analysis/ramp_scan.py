"""Vortices vs sound across quench speed and temperature, seen from the light.
Times tau from the end of the pump ramp. Per (ramp R, temperature T) set:
  mean light  -> phase-locked ringing (damped sine fit on the shot-averaged light)
  spread of the light level across shots (0.5 ms windows) -> part explained by the vortex number (mask count)
Output: ramp_scan.npz + printed tables."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, AGING, PY, HERE
import glob, h5py, numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.optimize import curve_fit
B = RUNS + "/tempscan"
RAMPS, TEMPS, SEEDS = (0.6, 1.8, 5.4), (10, 15, 20, 25), range(1001, 1151)
rate = 131.9e-3                     # clicks per us per photon, 7%
taus = np.arange(0.5, 20.01, 0.5)    # ms after ramp end
sos = butter(4, 2.5e3, fs=1e6, output="sos")

def path(R, T, s):
    g = glob.glob(f"{B}/out/T{T}/s{s}/*.hdf5" if R == 1.8 else f"{B}/out_r/R{R}/T{T}/s{s}/*.hdf5")
    return g[0] if g else None

def ring(tau, A, f, td, phi, c0, c1, t1):
    return A * np.exp(-tau / td) * np.cos(2 * np.pi * f * tau + phi) + c0 + c1 * np.exp(-tau / t1)

out = {}
for R in RAMPS:
    for T in TEMPS:
        Ls, nvs = [], []
        for s in SEEDS:
            p = path(R, T, s)
            if p is None: continue
            with h5py.File(p) as f:
                L = np.abs(f["cavity/alpha_post_quench"][:]) ** 2; nv = f["monitor/vortices_post_quench"][:]
            i0 = int(round(R * 1e3))
            Ls.append(L[i0:i0 + 21000]); nvs.append(nv[int(round(R * 10)):int(round(R * 10)) + 210])
        if len(Ls) < 20: continue
        Ls = np.array(Ls); nvs = np.array(nvs); n = len(Ls)
        # windows of 0.5 ms centred on taus
        lev = np.array([[l[int(t * 1e3) - 250:int(t * 1e3) + 250].mean() for t in taus] for l in Ls])
        nvt = nvs[:, np.round(taus * 10).astype(int).clip(0, 209)]
        m = lev.mean(0); sd = lev.std(0); shot = np.sqrt(m / (rate * 500))
        expl = np.zeros(len(taus)); slope = np.full(len(taus), np.nan)
        for j in range(len(taus)):
            if nvt[:, j].std() > 0:
                a, c = np.polyfit(nvt[:, j], lev[:, j], 1); slope[j] = a; expl[j] = (a * nvt[:, j]).std()
        # phase-locked ringing on the mean light, tau 0.2-10 ms
        Lm = sosfiltfilt(sos, Ls.mean(0)); tt = np.arange(200, 10000, 20); y = Lm[tt]; x = tt / 1e3
        best = None
        for f0 in (0.4, 0.55, 0.7, 0.9):
            try:
                pp, cv = curve_fit(ring, x, y, p0=[2, f0, 2, 0, y[-1], y[0] - y[-1], 1.5],
                                   bounds=([0, 0.2, 0.2, -np.pi, -np.inf, -np.inf, 0.05], [np.inf, 2, 30, np.pi, np.inf, np.inf, 20]), maxfev=20000)
                r = ((ring(x, *pp) - y) ** 2).mean()
                if best is None or r < best[0]: best = (r, pp, np.sqrt(np.diag(cv)))
            except Exception: pass
        out[(R, T)] = dict(n=n, m=m, sd=sd, shot=shot, expl=expl, slope=slope, nv=nvt.mean(0), nvsd=nvt.std(0), ring=best[1], ring_err=best[2], ring_res=np.sqrt(best[0]), Lmean=Lm[:12000:10])
        A, f, td = best[1][:3]; eA, ef, etd = best[2][:3]
        print(f"R={R} ms T={T} (n={n}): nv at tau=0.5/3/8 ms {nvt[:, 0].mean():.2f}/{nvt[:, 5].mean():.2f}/{nvt[:, 15].mean():.2f}; "
              f"ringing A={A:.2f}+-{eA:.2f} ph f={f:.3f}+-{ef:.3f} kHz damping {td:.2f}+-{etd:.2f} ms; "
              f"spread tau=3/8 ms {sd[5]:.2f}/{sd[15]:.2f} ph (vortex part {expl[5]:.2f}/{expl[15]:.2f}, counting {shot[5]:.2f}); photons/vortex {np.nanmedian(slope[2:20]):.2f}", flush=True)
np.savez(f"{B}/ramp_scan.npz", taus=taus, keys=np.array([f"{k[0]}_{k[1]}" for k in out]),
         **{f"{k[0]}_{k[1]}_{q}": v[q] for k, v in out.items() for q in ("m", "sd", "shot", "expl", "slope", "nv", "nvsd", "ring", "ring_err", "Lmean")},
         **{f"{k[0]}_{k[1]}_n": v["n"] for k, v in out.items()})

"""Kick readout of the wave response (protocol B, one kick per run) against the ground truth of its kick-free twin.
For every run RUNS/wave/L24_V{V}/k{K}_t{TAU}/s{seed}:
  counts   : readout/photons_expected (mean detected counts, 7 %, delay 0.2-0.48 ms <-> r = 1.66-3.99 um)
  envelope : light during the 1 ms readout averaged over one grating period (63.3 us bins) -> profile vs r = 8.32 um/ms * delay
Truth (twin frame at the kick time, wave_overlap.wave_vortex_split): |G|^2, |D|^2, |C_full|^2, |C_wave|^2, |C_vort|^2 over the
same r window and as profiles; n_v.
Calibration from the UNQUENCHED gas (VP_high 1.6, seeds with a twin): a = <(counts - b) / |G|^2>, b = per-shot background
= the twin's own light in the counting window (checked against the kick-0 controls).
Prints: calibration, faithfulness R = (counts - b) / (a |G|^2) per VP_high and tau (1 = faithful), per-shot correlations
(all shots and within each VP_high), then the measured wave-response curve |C|^2_meas = (counts - b) / (a <|D|^2>) next to
the true |C_full|^2, |C_wave|^2, |C_vort|^2 and n_v.  Only the standard set: kick 0.2, readout pump 1.5, nominal N.
Output: RUNS/wave/readout_table.npz.  Usage: wave_readout.py"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import glob, re, h5py, numpy as np
from multiprocessing import Pool
from wave_overlap import wave_vortex_split, kick_velocity
DX = 28 / 279; RW = (1.66, 3.99); V_KICK = kick_velocity(); BIN = 63              # us, one period of the 15.8 kHz grating modulation
def truth_frame(V, seed, tau):
    g = glob.glob(f"{RUNS}/wave/L24_V{V}/truth/s{seed}/*.hdf5")
    if not g: return None
    with h5py.File(g[0]) as f:
        t = f["monitor/state_times_post_quench"][:] * 1e3; j = np.argmin(abs(t - (1.8 + tau)))
        if abs(t[j] - 1.8 - tau) > 0.02: return None
        psi = f["states/post_quench"][j]; nv = f["monitor/vortices_post_quench"][j]
        # background = the twin's own light in the counting window (readout pump = VP_low = 1.5, so the twin IS the kick-0 run)
        al = np.abs(f["cavity/alpha_post_quench"][:]) ** 2; al = al.reshape(len(al), -1).sum(1)
        i0 = int(round((1.8 + tau) * 1e3)); bg = al[i0 + 200:i0 + 480].sum() * 1e-6 * 4 * np.pi * 150e3 * 0.07
    r, Cf, Cw, Cv, D, G = wave_vortex_split(psi, DX, box_um=24); k = (r >= RW[0]) & (r <= RW[1])
    return dict(r=r, nv=nv, bg=bg, prof=np.array([abs(G) ** 2, abs(D) ** 2, abs(Cf) ** 2, abs(Cw) ** 2, abs(Cv) ** 2]),
                win=np.array([np.mean(abs(x[k]) ** 2) for x in (G, D, Cf, Cw, Cv)]))
PAT = re.compile(r"L24_V([\d.]+)(?:_N(\d+))?/k([\d.]+)_t([\d.]+)(?:_rvp([\d.]+))?/s(\d+)")
def one(p):
    m = PAT.search(p)
    if m is None or m[2] or m[5]: return None                       # atom-number / readout-pump variants: other scripts
    V, K, tau, seed = m[1], float(m[3]), float(m[4]), int(m[6])
    with h5py.File(p) as f:
        cnt = f["readout/photons_expected"][0]; rt = f["readout/time"][0] * 1e3; a = np.abs(f["cavity/alpha_post_quench"][:]) ** 2
    a = a.reshape(len(a), -1).sum(1)
    i0 = int(round(rt * 1e3)); L = a[i0:i0 + 1000]; nb = len(L) // BIN
    env = L[:nb * BIN].reshape(nb, BIN).mean(1); r_env = V_KICK * (np.arange(nb) + 0.5) * BIN * 1e-3
    return dict(V=V, K=K, tau=tau, seed=seed, counts=cnt, env=env, r_env=r_env, truth=truth_frame(V, seed, tau))
def corr(x, y): return np.corrcoef(x, y)[0, 1] if len(x) > 2 else np.nan
if __name__ == "__main__":
    P = sorted(glob.glob(f"{RUNS}/wave/L24_V*/k*_t*/s*/*.hdf5"))
    with Pool(12) as pool: rows = [x for x in pool.map(one, P) if x is not None]
    print(f"{len(rows)} readout runs ({sum(x['truth'] is not None for x in rows)} with a twin)")
    K0 = 0.2
    ctl = [x for x in rows if x["K"] == 0 and x["truth"] is not None]
    print("kick-0 controls vs the twin's own light in the window (the per-shot background b):")
    for V, tau in sorted({(x["V"], x["tau"]) for x in ctl}, key=lambda z: (float(z[0]), z[1])):
        c = [(x["counts"], x["truth"]["bg"]) for x in ctl if x["V"] == V and x["tau"] == tau]
        print(f"   VP_high {V:>3s} tau {tau:g}: k0 counts {np.mean([z[0] for z in c]):.3f}, twin {np.mean([z[1] for z in c]):.3f}, max |diff| {max(abs(z[0]-z[1]) for z in c):.3f}")
    for x in rows:
        x["b"] = x["truth"]["bg"] if x["truth"] is not None else 0.0
    ref = [x for x in rows if x["V"] == "1.6" and x["K"] == K0 and x["truth"] is not None]
    q = np.array([(x["counts"] - x["b"]) / x["truth"]["win"][0] for x in ref]); a = q.mean()
    print(f"calibration (unquenched gas, kick {K0}, n={len(q)}): a = {a:.1f} counts per |G|^2, rms {q.std()/a*100:.1f} %")
    main = [x for x in rows if x["K"] == K0 and x["V"] != "1.6" and x["truth"] is not None]
    Vs = sorted({x["V"] for x in main}, key=float)
    G2 = np.array([x["truth"]["win"][0] for x in main]); Y = np.array([x["counts"] - x["b"] for x in main])
    print(f"per-shot corr counts vs |G|^2, all quenched shots (n={len(main)}): {corr(G2, Y):.3f}")
    for V in Vs:
        k = np.array([x["V"] == V for x in main])
        print(f"   VP_high {V:>3s}: corr {corr(G2[k], Y[k]):.3f} (n={k.sum()})   mean R = {np.mean(Y[k]/(a*G2[k])):.2f}")
    D2 = np.mean([x["truth"]["win"][1] for x in main + ref])
    print(f"<|D|^2> over r window = {D2:.3f} (geometry; same in every gas)")
    print("\nper VP_high and tau (mean ± sem over seeds):  R = (counts-b)/(a|G|^2);  |C|^2 measured vs true;  true wave / vortex factor;  n_v")
    out = []
    for V in Vs:
        print(f" VP_high {V}:  tau     R            |C|^2 meas     true_full  true_wave  true_vort   n_v   (n)")
        for tau in sorted({x["tau"] for x in main if x["V"] == V}):
            s_ = [x for x in main if x["V"] == V and x["tau"] == tau]; c = np.array([x["counts"] for x in s_]); bb = np.array([x["b"] for x in s_])
            tt = np.array([x["truth"]["win"] for x in s_]); R = (c - bb) / (a * tt[:, 0]); m = (c - bb) / (a * D2)
            nv = np.mean([x["truth"]["nv"] for x in s_]); sem = lambda z: z.std() / np.sqrt(len(z))
            print(f"           {tau:5.2f}  b={bb.mean():5.2f}  {R.mean():.2f}±{sem(R):.2f}    {m.mean():.3f}±{sem(m):.3f}    {tt[:,2].mean():.3f}      {tt[:,3].mean():.3f}      {tt[:,4].mean():.3f}   {nv:5.1f}  ({len(s_)})")
            out.append((float(V), tau, R.mean(), sem(R), m.mean(), sem(m), *tt[:, 2:].mean(0), nv, len(s_)))
    print("\nkick-strength scan (tau 0.5 and 2 ms): calibration per kick from the unquenched gas; R mean [rms over seeds] (n)")
    for K in sorted({x["K"] for x in rows if x["K"] > 0}):
        rf = [(x["counts"] - x["b"]) / x["truth"]["win"][0] for x in rows if x["V"] == "1.6" and x["K"] == K and x["truth"] is not None]
        if not rf: continue
        aK = np.mean(rf); line = []
        for V in Vs:
            for tau in (0.5, 2.0):
                R = np.array([(x["counts"] - x["b"]) / (aK * x["truth"]["win"][0]) for x in rows
                              if x["V"] == V and x["K"] == K and x["tau"] == tau and x["truth"] is not None])
                if len(R): line.append(f"V{V} t{tau:g}: {R.mean():.2f}[{R.std():.2f}]({len(R)})")
        print(f"  k{K:<4g} a = {aK:6.1f} ({aK/K**2:.0f} per k^2, cal rms {np.std(rf)/aK*100:.1f} %)  " + "  ".join(line))
    np.savez(f"{RUNS}/wave/readout_table.npz", table=np.array(out), cols=np.array("V tau R R_sem C2meas C2meas_sem C2full C2wave C2vort nv n".split()),
             a=a, D2=D2, bg=np.array([x["b"] for x in rows]),
             V=np.array([float(x["V"]) for x in rows]), K=np.array([x["K"] for x in rows]), tau=np.array([x["tau"] for x in rows]),
             seed=np.array([x["seed"] for x in rows]), counts=np.array([x["counts"] for x in rows]),
             win=np.array([x["truth"]["win"] if x["truth"] else np.full(5, np.nan) for x in rows]),
             env=np.array([x["env"] for x in rows]), r_env=rows[0]["r_env"])

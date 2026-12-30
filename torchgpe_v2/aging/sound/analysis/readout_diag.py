"""Where does the kick-readout count deficit in quenched gases come from?

Runs: RUNS/wave/diag/V{V}_s{seed} (protocol B, kick 0.6 at tau = 2 ms, readout pump 0.3,
frames every 20 us through the readout).  Three checks per run:

 1. cavity side:  photons(s) = |alpha(s)|^2  vs  |Theta(s)|^2 (Theta = monitor/order, the
    cavity-mode density overlap).  Their ratio is the cavity response; if it is the same in
    every gas the deficit is on the atom side.
 2. atom side, population:  N_q(s) = norm of the frames inside a disc of radius KR around the
    four kick momenta (+-k, +-k).  Expected kick^2/4 (times the depletion of the gas).
 3. atom side, coherence:  Theta_kick(s) = sum over the 4 kicks of <psi_0(s)| e^{-i q x} psi_q(s)>,
    with psi_0 / psi_q the frame filtered around 0 / q.  Its modulus divided by
    sqrt(N_0 N_q) is the coherence the cavity reads; compared with |G(v s)| of the pre-kick frame.
 4. which side loses the coherence:  two-time  |<psi_0(s)| T_vs psi_pre>|  (has the unkicked gas
    moved on?) and fidelity |<psi_q(s)| e^{iqx} T_vs psi_pre>| (are the kicked atoms still a
    translated copy?).
 5. model:  the kicked atoms pick up the mean-field phase  -c int_0^s n(x - v(s-t)e, t)/nbar dt  along their path
    (c = 2 g nbar / hbar for the Hartree + exchange shift of a distinguishable fast atom).  Prints the modelled coherence
    for several c (rad/ms) next to the measured one.  mu/hbar (global phase rotation of psi_0) is printed for reference;
    it contains the pump-lattice offset, so it is NOT the coupling.

Usage:  python readout_diag.py            (prints the table, writes RUNS/wave/diag/diag.npz)
"""
import glob, os
import h5py
import numpy as np
from paths import RUNS
from wave_overlap import diag_overlap, kick_velocity

KR = 4.0          # um^-1, momentum filter radius (kick momenta sit 11.4 um^-1 from 0 and from each other)
D = os.environ.get("DIAG_DIR", f"{RUNS}/wave/diag")


def load(path):
    f = h5py.File(glob.glob(f"{path}/*.hdf5")[0], "r")
    a = dict(f.attrs)
    t_st = f["monitor/state_times_post_quench"][:]
    t0 = a["T_ramp_down"] + a["readout_start"]
    dt = a["dt"]
    alpha = f["cavity/alpha_post_quench"][:]
    order = f["monitor/order_post_quench"][:, 0]
    Dt = f["monitor/Delta_tilde_post_quench"][:]
    N = f["monitor/N_post_quench"][:]
    i0 = int(round(t0 / dt))
    seg = slice(i0, i0 + int(round(a["readout_time"] / dt)))
    j = np.where((t_st >= t0 - 1e-9) & (t_st <= t0 + a["readout_time"] + 1e-9))[0]
    pre = np.argmin(np.abs(t_st - t0))
    return dict(a=a, s=np.arange(seg.stop - seg.start) * dt, alpha=alpha[seg], order=order[seg],
                Dt=Dt[seg], N=N[seg], states=f["states/post_quench"][j], ts=t_st[j] - t0,
                pre=f["states/post_quench"][pre], counts=f["readout/photons_expected"][0])


def masks(n, L_um, k_um):
    k = 2 * np.pi * np.fft.fftfreq(n, d=L_um / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    m0 = KX ** 2 + KY ** 2 < KR ** 2
    q = [(sx * k_um, sy * k_um) for sx in (1, -1) for sy in (1, -1)]
    mq = [(KX - qx) ** 2 + (KY - qy) ** 2 < KR ** 2 for qx, qy in q]
    return m0, q, mq


def split(psi, L_um, k_um, X, Y):
    """N_0, N_q (sum of 4), and sum_q <psi_0| e^{-i q x} psi_q> (all as fractions of the norm)."""
    n = psi.shape[0]
    m0, q, mq = masks(n, L_um, k_um)
    F = np.fft.fft2(psi)
    tot = (np.abs(psi) ** 2).sum()
    p0 = np.fft.ifft2(F * m0)
    N0 = (np.abs(p0) ** 2).sum() / tot
    Nq, ov = 0.0, 0.0
    for (qx, qy), m in zip(q, mq):
        pq = np.fft.ifft2(F * m)
        Nq += (np.abs(pq) ** 2).sum() / tot
        ov += abs((np.conj(p0) * np.exp(-1j * (qx * X + qy * Y)) * pq).sum() / tot)
    return N0, Nq, ov / 4


def shift(f, d, KX, KY):
    return np.fft.ifft2(np.fft.fft2(f) * np.exp(-1j * (KX * d[0] + KY * d[1])))


def path_model(r, L, k_um, lams=(0, 20, 25, 30, 35, 40), win=(0.2, 0.48)):
    """Window-mean of measured coherence, two-time overlap, kicked-part fidelity and the
    path-phase model coherence for each coupling c = lams (rad/ms).  Frames, times in ms."""
    n = r["pre"].shape[0]; v = kick_velocity()
    x = (np.arange(n) - n / 2) * L / n; X, Y = np.meshgrid(x, x, indexing="ij")
    kk = 2 * np.pi * np.fft.fftfreq(n, d=L / n); KX, KY = np.meshgrid(kk, kk, indexing="ij")
    m0, q, mq = masks(n, L, k_um)
    ts = r["ts"] * 1e3
    P0 = [np.fft.ifft2(np.fft.fft2(p) * m0) for p in r["states"]]
    mu = np.median([-np.angle((np.conj(P0[i]) * P0[i + 1]).sum()) / (ts[i + 1] - ts[i])
                    for i in range(len(P0) - 1)])
    rho = [abs(p) ** 2 for p in P0]
    nbar = rho[0][rho[0] > 0.5 * np.median(rho[0][rho[0] > 0.1 * rho[0].max()])].mean()
    pre0 = np.fft.ifft2(np.fft.fft2(r["pre"]) * m0)
    acc = {k: [] for k in ["meas", "twotime", "fidelity", "Geq"] + [f"c{l:g}" for l in lams]}
    for i, s in enumerate(ts):
        if not (win[0] <= s < win[1]):
            continue
        F = np.fft.fft2(r["states"][i]); p0 = P0[i]; n0 = np.linalg.norm(p0)
        row = {k: 0.0 for k in acc}
        for (qx, qy), m in zip(q, mq):
            e = np.array([qx, qy]) / np.hypot(qx, qy)
            T = shift(pre0, v * s * e, KX, KY); nT = np.linalg.norm(T)
            pq = np.fft.ifft2(F * m); nq = np.linalg.norm(pq)
            plane = np.exp(1j * (qx * X + qy * Y))
            row["meas"] += abs((np.conj(p0) * np.conj(plane) * pq).sum()) / n0 / nq / 4
            row["twotime"] += abs((np.conj(p0) * T).sum()) / n0 / nT / 4
            row["fidelity"] += abs((np.conj(pq) * plane * T).sum()) / nq / nT / 4
            row["Geq"] += abs((np.conj(pre0) * T).sum()) / nT ** 2 / 4
            I = np.zeros_like(X)            # int_0^s n(x - v(s-t)e, t)/nbar dt
            for j in range(i):
                I += (ts[j + 1] - ts[j]) * shift(rho[j] / nbar, v * (s - ts[j]) * e, KX, KY).real
            for l in lams:
                tg = T * np.exp(-1j * l * I)
                row[f"c{l:g}"] += abs((np.conj(p0) * tg).sum()) / n0 / nT / 4
        for k in acc:
            acc[k].append(row[k])
    return mu, {k: float(np.mean(v_)) for k, v_ in acc.items()}


if __name__ == "__main__":
    rows, out = [], {}
    for path in sorted(glob.glob(f"{D}/V*_s*")):
        r = load(path)
        a = r["a"]
        L = a["grid_size"] * 1e6
        n = r["pre"].shape[0]
        x = (np.arange(n) - n / 2) * L / n
        X, Y = np.meshgrid(x, x, indexing="ij")
        k_um = 2 * np.pi / 780.24e-9 * 1e-6
        ph = np.abs(r["alpha"]) ** 2
        ph = ph.reshape(len(ph), -1).sum(1)
        th2 = np.abs(r["order"]) ** 2
        w = (r["s"] >= 0.2e-3) & (r["s"] < 0.48e-3)
        resp = ph[w].sum() / th2[w].sum()                       # cavity response photons / Theta^2
        sp = [split(p, L, k_um, X, Y) for p in r["states"]]
        N0, Nq, ov = map(np.array, zip(*sp))
        coh = ov / np.sqrt(N0 * Nq / 4)                          # per-kick normalised coherence
        rG, G = diag_overlap(r["pre"], L / n, 6.0)
        v = kick_velocity()
        Gv = np.interp(r["ts"] * 1e3 * v, rG, np.abs(G))
        tw = (r["ts"] >= 0.2e-3) & (r["ts"] < 0.48e-3)
        name = path.split("/")[-1]
        out[name] = dict(s=r["s"], ph=ph, th2=th2, ts=r["ts"], N0=N0, Nq=Nq, coh=coh, Gv=Gv, counts=r["counts"])
        rows.append((name, r["counts"], resp, Nq[1:].mean(), coh[tw].mean(), Gv[tw].mean(),
                     (coh[tw] / Gv[tw]).mean(), th2[w].mean()))
    print("\nwhere the coherence goes (window 0.2-0.48 ms):")
    for path in sorted(glob.glob(f"{D}/V*_s*")):
        r = load(path); L = r["a"]["grid_size"] * 1e6
        mu, m = path_model(r, L, 2 * np.pi / 780.24e-9 * 1e-6)
        print(f"{path.split('/')[-1]:12s} mu/hbar {mu:5.2f} rad/ms  " + "  ".join(f"{k} {v_:.3f}" for k, v_ in m.items()), flush=True)
    print(f"\n{'run':12s} {'counts':>7s} {'ph/Th2':>9s} {'N_q':>6s} {'coh_win':>8s} {'|G|win':>7s} {'coh/|G|':>8s} {'<Th2>':>9s}")
    for r in rows:
        print(f"{r[0]:12s} {r[1]:7.1f} {r[2]:9.3e} {r[3]:6.4f} {r[4]:8.3f} {r[5]:7.3f} {r[6]:8.3f} {r[7]:9.3e}")
    np.savez(f"{D}/diag.npz", **{k + "__" + kk: vv for k, d in out.items() for kk, vv in d.items()})

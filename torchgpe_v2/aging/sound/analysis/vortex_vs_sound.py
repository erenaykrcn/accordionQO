"""How much of the post-quench light relaxation is vortices and how much is sound?
40 T=20 runs with frames every 0.1 ms. Per frame: density-weighted velocity w = sqrt(n) v split (Helmholtz, in k space)
into incompressible (vortices) and compressible (sound) parts, plus quantum pressure. Energies in nK per atom.
Two versions: raw field, and field coarse-grained over the lattice (Gaussian sigma 0.39 um, as for vortex detection).
Output: vvs.npz with all time series."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, AGING, PY, HERE
import sys, glob, h5py, numpy as np
sys.path.insert(0, AGING)
from live_vortex import smooth

G, n = 10.0, 100; dx = G / (n - 1)
k = 2 * np.pi * np.fft.fftfreq(n, dx); KX, KY = np.meshgrid(k, k, indexing="ij"); K2 = KX**2 + KY**2; K2[0, 0] = 1
UNIT = 5.5815 / 2  # hbar^2/(2m um^2) in nK for 87Rb

def energies(psi):
    nn = np.abs(psi) ** 2; Ntot = nn.sum() * dx**2
    P = np.fft.fft2(psi)
    gx = np.fft.ifft2(1j * KX * P); gy = np.fft.ifft2(1j * KY * P)
    jx = np.imag(np.conj(psi) * gx); jy = np.imag(np.conj(psi) * gy)       # n * grad(phase)
    a = np.sqrt(nn); ok = nn > 1e-4 * nn.max()
    wx = np.where(ok, jx / np.where(ok, a, 1), 0); wy = np.where(ok, jy / np.where(ok, a, 1), 0)
    Wx, Wy = np.fft.fft2(wx), np.fft.fft2(wy)
    L = (KX * Wx + KY * Wy) / K2; Cx, Cy = KX * L, KY * L                  # compressible (curl-free) part
    Ix, Iy = Wx - Cx, Wy - Cy
    e = lambda X, Y: (np.abs(X) ** 2 + np.abs(Y) ** 2).sum() / n**2 * dx**2 * UNIT / Ntot
    A = np.fft.fft2(a); qx = np.fft.ifft2(1j * KX * A).real; qy = np.fft.ifft2(1j * KY * A).real
    Eq = (qx**2 + qy**2).sum() * dx**2 * UNIT / Ntot
    Etot = (np.abs(gx) ** 2 + np.abs(gy) ** 2).sum() * dx**2 * UNIT / Ntot
    return e(Ix, Iy), e(Cx, Cy), Eq, Etot

paths = sorted(glob.glob(RUNS + "/tempscan/states/T20/s*/*.hdf5"))
out = {k_: [] for k_ in ("Ei", "Ec", "Eq", "Et", "Ei_s", "Ec_s", "Eq_s", "light", "order", "nv", "N")}
for p in paths:
    with h5py.File(p) as f:
        S = f["states/post_quench"][:]; tv = f["monitor/state_times_post_quench"][:] * 1e3
        L = np.abs(f["cavity/alpha_post_quench"][:]) ** 2; O = np.abs(f["monitor/order_post_quench"][:, 0])
        nv = f["monitor/vortices_post_quench"][:]; Nt = f["monitor/N_post_quench"][:]
    r = np.array([energies(s) for s in S]); rs = np.array([energies(smooth(s, 0.39 / dx)) for s in S])
    # light and order averaged over +-50 us around each frame (1 us samples)
    idx = np.clip(np.round(tv * 1e3).astype(int), 0, len(L) - 1)
    win = lambda y: np.array([y[max(0, i - 50): i + 50].mean() for i in idx])
    for j, kk in enumerate(("Ei", "Ec", "Eq", "Et")): out[kk].append(r[:, j]); out[kk + "_s"].append(rs[:, j]) if kk != "Et" else None
    out["light"].append(win(L)); out["order"].append(win(O)); out["nv"].append(nv); out["N"].append(win(Nt))
    print(p.split("/")[-2], flush=True)
np.savez(RUNS + "/tempscan/vvs.npz", t=tv, **{k_: np.array(v) for k_, v in out.items()})

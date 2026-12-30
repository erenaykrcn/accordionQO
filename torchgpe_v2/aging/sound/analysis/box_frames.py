"""Ground truth from frames (box scan, seeds with states): per frame
  nv_box  : vortices over the box minus 0.6 um (smoothed field, sigma 0.39 um)
  Ei, Ec  : incompressible / compressible kinetic energy of the coarse-grained field (nK per atom)
  ell     : coherence length, g1(r) of the coarse-grained field in the box interior drops to 1/e
Usage: box_frames.py L R  -> frames_L{L}_R{sys.argv[2]}.npz"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, AGING, PY, HERE
import sys, glob, h5py, numpy as np
sys.path.insert(0, AGING)
from live_vortex import smooth, winding
B = RUNS + "/boxscan"; L = int(sys.argv[1]); R = float(sys.argv[2].split("_")[0])
G, n = {8: (10.0, 100), 16: (20.0, 200), 24: (28.0, 280), 32: (37.0, 368)}[L]
dx = G / (n - 1); xc = np.linspace(-G / 2, G / 2, n)[:-1] + dx / 2; UNIT = 5.5815 / 2
k = 2 * np.pi * np.fft.fftfreq(n, dx); KX, KY = np.meshgrid(k, k, indexing="ij"); K2 = KX**2 + KY**2; K2[0, 0] = 1
x = np.linspace(-G / 2, G / 2, n); X, Y = np.meshgrid(x, x, indexing="ij")
inner = (np.abs(X) < L / 2 - 1.0) & (np.abs(Y) < L / 2 - 1.0)
rr = np.sqrt((np.arange(n) - n // 2)[:, None] ** 2 + (np.arange(n) - n // 2)[None, :] ** 2) * dx
rb = np.arange(0, L / 2, 0.2)

def autocorr(f, m):
    F = np.fft.fft2(f * m, s=(2 * n, 2 * n)); M = np.fft.fft2(m.astype(float), s=(2 * n, 2 * n))
    c = np.fft.ifft2(np.abs(F) ** 2); w = np.fft.ifft2(np.abs(M) ** 2).real
    c = np.fft.fftshift(c)[n - n // 2:n + n - n // 2, n - n // 2:n + n - n // 2]; w = np.fft.fftshift(w)[n - n // 2:n + n - n // 2, n - n // 2:n + n - n // 2]
    return c.real / np.maximum(w, 1)

def frame(psi):
    s = smooth(psi, 0.39 / dx)
    w = np.abs(winding(s)); ins = (np.abs(xc)[:, None] < L / 2 - 0.6) & (np.abs(xc)[None, :] < L / 2 - 0.6)
    nvb = w[ins].sum()
    nn = np.abs(s) ** 2; Nt = nn.sum() * dx**2; P = np.fft.fft2(s)
    gx = np.fft.ifft2(1j * KX * P); gy = np.fft.ifft2(1j * KY * P)
    jx = np.imag(np.conj(s) * gx); jy = np.imag(np.conj(s) * gy); a = np.sqrt(nn); ok = nn > 1e-3 * nn.max()
    wx = np.where(ok, jx / np.where(ok, a, 1), 0); wy = np.where(ok, jy / np.where(ok, a, 1), 0)
    Wx, Wy = np.fft.fft2(wx), np.fft.fft2(wy); Lp = (KX * Wx + KY * Wy) / K2; Cx, Cy = KX * Lp, KY * Lp
    e = lambda A, Bb: (np.abs(A) ** 2 + np.abs(Bb) ** 2).sum() / n**2 * dx**2 * UNIT / Nt
    Ei, Ec = e(Wx - Cx, Wy - Cy), e(Cx, Cy)
    # g1 of the phase field: psi/|psi| (density fluctuations removed), box interior
    ph = np.where(ok, s / np.where(ok, a, 1), 0)
    g = autocorr(ph, inner & ok); g = g / g[n // 2, n // 2]
    prof = np.array([g[(rr >= r0) & (rr < r0 + 0.2)].mean() for r0 in rb])
    below = np.flatnonzero(prof < np.exp(-1))
    ell = rb[below[0]] if len(below) else np.inf
    return nvb, Ei, Ec, ell, prof

if __name__ == "__main__":
    GL = sys.argv[3] if len(sys.argv) > 3 else f"{B}/out/L{L}/R{sys.argv[2]}/T20/s*/*.hdf5"; STEP = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    P = sorted(glob.glob(GL)); rows = []; profs = []; T = None
    for p in P:
        with h5py.File(p) as f:
            if f["states/post_quench"].shape[0] < 10: continue
            S = f["states/post_quench"]; tv = f["monitor/state_times_post_quench"][:] * 1e3 - R
            keep = np.flatnonzero(tv >= -0.01)[::STEP]          # every 0.2 ms from the ramp end
            out = [frame(S[i]) for i in keep]
        T = tv[keep]; rows.append([o[:4] for o in out]); profs.append([o[4] for o in out]); print(p.split("/")[-2], flush=True)
    rows = np.array(rows, float)
    np.savez(sys.argv[4] if len(sys.argv) > 4 else f"{B}/frames_L{L}_R{sys.argv[2]}.npz", t=T, nv=rows[..., 0], Ei=rows[..., 1], Ec=rows[..., 2], ell=rows[..., 3], prof=np.array(profs), rb=rb)

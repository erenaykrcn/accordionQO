"""Last light step and last vortex event per run.
Light: exactly the notebook (examples/Quench.ipynb, plateau cell): remove the two oscillations, fit flat plateaus + jumps
(same bin_ms, min_seg, pen, window). Then jumps smaller than DMIN photons are merged away, smallest first, with the
plateau levels recomputed after each merge. Last step = last remaining DOWNWARD jump (a vortex loss lowers the light).
Truth: script7's vortex count every 0.1 ms, 0.5 ms median; last event = last time it goes down."""
import glob, re, numpy as np, h5py
from scipy.ndimage import median_filter, uniform_filter1d
from paths import RUNS, RESULTS
F0, F1, BIN, MIN_SEG, PEN = 0.2, 0.99, 0.05, 1.0, 15.0

def mode_freq(y, lo, hi, t_from=3.0):
    k = np.arange(int(t_from * 1000), len(y) - 600, 10); x = k * 1e-3
    s = (y[k] - np.polyval(np.polyfit(x, y[k], 5), x)) * np.hanning(len(x)); f = np.arange(lo, hi, 5.0)
    return f[np.abs(np.exp(-2j * np.pi * np.outer(f, x) / 1e3) @ s).argmax()]

def remove_mode(y, t_ms, f0, n_per=3.0):
    base = median_filter(y, int(round(1e6 / f0)) | 1, mode="nearest"); ph = np.exp(-2j * np.pi * f0 * t_ms * 1e-3)
    z = (y - base) * ph; w = int(round(n_per * 1e6 / f0))
    zl = uniform_filter1d(z.real, w, mode="nearest") + 1j * uniform_filter1d(z.imag, w, mode="nearest")
    return y - 2 * np.real(zl / ph)

def plateau_bounds(y):
    """Notebook's plateau_fit; returns binned light and plateau borders (bin index)."""
    n = int(round(BIN * 1000)); m = len(y) // n; yb = y[:m * n].reshape(m, n).mean(1)
    r = yb - median_filter(yb, int(round(1 / BIN)) | 1, mode="nearest"); s2 = (1.4826 * np.median(np.abs(r - np.median(r))))**2
    c1, c2 = np.r_[0, np.cumsum(yb)], np.r_[0, np.cumsum(yb**2)]; L = max(2, int(round(MIN_SEG / BIN)))
    F = np.full(m + 1, np.inf); F[0] = -PEN * s2; last = np.zeros(m + 1, int)
    for e in range(L, m + 1):
        s = np.arange(0, e - L + 1); s = s[np.isfinite(F[s])]
        cost = (c2[e] - c2[s]) - (c1[e] - c1[s])**2 / (e - s); j = np.argmin(F[s] + cost); F[e] = F[s[j]] + cost[j] + PEN * s2; last[e] = s[j]
    b = [m]
    while b[-1] > 0: b.append(last[b[-1]])
    return yb, b[::-1]

def clean(light):
    t = np.arange(len(light)) * 1e-3; y = light.astype(float)
    for lo, hi in ((3000, 7000), (350, 1500)): y = remove_mode(y, t, mode_freq(y, lo, hi))
    return y

def merge(yb, b, dmin):
    b = list(b)
    while len(b) > 2:
        lv = [yb[p:q].mean() for p, q in zip(b[:-1], b[1:])]; d = np.diff(lv); i = np.argmin(np.abs(d))
        if abs(d[i]) >= dmin: break
        b.pop(i + 1)
    lv = np.array([yb[p:q].mean() for p, q in zip(b[:-1], b[1:])])
    return b, lv

def load(c):
    out = []
    for p in sorted(glob.glob(f"{RUNS}/{c}/s*/*.hdf5"), key=lambda p: int(re.search(r"/s(\d+)/", p)[1])):
        with h5py.File(p) as f:
            a = f["cavity/alpha_post_quench"][:]
            out.append(dict(seed=int(re.search(r"/s(\d+)/", p)[1]), light=np.abs(a.reshape(len(a), -1)[:, 0])**2,
                            nv=f["monitor/vortices_post_quench"][:], tv=f["monitor/state_times_post_quench"][:] * 1e3,
                            N=f["monitor/N_post_quench"][:], Dt=f["monitor/Delta_tilde_post_quench"][:],
                            order=np.abs(f["monitor/order_post_quench"][:]).reshape(len(a), -1)[:, 0]))
    return out

def prepare(r):
    y = clean(r["light"]); n = len(y); i0 = int(F0 * n); i1 = int(F1 * n)
    r["y"], r["t0"] = y, i0 * 1e-3; r["yb"], r["b"] = plateau_bounds(y[i0:i1])
    k = median_filter(r["nv"].astype(int), 5, mode="nearest"); dn = np.flatnonzero(np.diff(k) < 0)
    r["k"] = k; r["t_true"] = r["tv"][dn[-1] + 1] if len(dn) else np.nan; r["n_end"] = int(k[-1])
    return r

def steps(r, dmin):
    """[(time ms, jump, level before)] of all accepted jumps."""
    b, lv = merge(r["yb"], r["b"], dmin)
    return [(r["t0"] + q * BIN, lv[i + 1] - lv[i], lv[i]) for i, q in enumerate(b[1:-1])]

def last_down(r, dmin):
    s = [x for x in steps(r, dmin) if x[1] < 0]
    return s[-1][0] if s else np.nan

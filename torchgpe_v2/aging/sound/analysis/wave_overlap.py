"""Overlap G(d) = sum over the 4 diagonal kick directions of int psi*(x + d e_j) psi(x) dx / N, from a frame (full field).
The kick sends atoms along (+-1,+-1)/sqrt2 at v = hbar sqrt2 k_L / m; the cavity sees the grating between them and the rest,
so the light at delay s should follow |G(v s)|^2 (times the build-up of the density grating, sin^2(omega s)).
That holds in the unquenched gas; in quenched gases the readout deviates in a reproducible way (README 5.6).
Also: the phase-only version (psi/|psi|, density weight kept: g1-like) for comparison."""
import numpy as np
HBAR, M = 1.054571817e-34, 1.443160648e-25
def kick_velocity(k_um=None):
    """um/ms for momentum sqrt2 k_L; k_L from the pump wavelength used by the code (D2 + atomic detuning ~ 780.24 nm)."""
    k = 2 * np.pi / 780.24e-9 if k_um is None else k_um * 1e6
    return HBAR * np.sqrt(2) * k / M * 1e3   # m/s -> um/ms
def diag_overlap(psi, dx_um, rmax_um=10.0):
    """G(r) at r = i*dx*sqrt2 (i = 0..), averaged over the 4 diagonals, normalised to G(0) = 1. Returns r (um), G (complex)."""
    n = psi.shape[0]; N = (np.abs(psi) ** 2).sum()
    F = np.fft.fft2(psi, s=(2 * n, 2 * n)); C = np.fft.ifft2(np.conj(F) * F)   # C[d] = sum_x psi*(x) psi(x+d)
    imax = int(rmax_um / (dx_um * np.sqrt(2))); out = []
    for i in range(imax + 1):
        g = [C[i % (2 * n), i % (2 * n)], C[-i % (2 * n), -i % (2 * n)], C[i % (2 * n), -i % (2 * n)], C[-i % (2 * n), i % (2 * n)]]
        out.append(np.mean(g) / N)
    return np.arange(imax + 1) * dx_um * np.sqrt(2), np.array(out)


# ---------------------------------------------------------------- wave / vortex split of the phase (ground truth)
def _diag(C, n, imax):
    """average of C[d] over the 4 diagonals at d = i*(+-1,+-1), i = 0..imax (C on a 2n x 2n zero-padded grid)."""
    m = 2 * n
    return np.array([np.mean([C[i % m, i % m], C[-i % m, -i % m], C[i % m, -i % m], C[-i % m, i % m]]) for i in range(imax + 1)])

def _corr(f, imax):
    n = f.shape[0]; F = np.fft.fft2(f, s=(2 * n, 2 * n)); return _diag(np.fft.ifft2(np.conj(F) * F), n, imax)

def wave_vortex_split(psi, dx_um, rmax_um=10.0, sigma_um=0.0, box_um=None, rho_cut=0.05):
    """Phase coherence along the kick diagonals, split into waves and vortices.
    v = Im(psi* grad psi)/rho inside the gas (rho > rho_cut * median of the box), 0 outside; Helmholtz split on the grid:
    curl-free part = grad theta_w (theta_w from k-space), the rest is the vortex flow.  e^{i theta_v} = (psi/|psi|) e^{-i theta_w}.
    C_X(r) = sum a(x) a(x+d) e^{i(phi_X(x+d) - phi_X(x))} / sum a(x) a(x+d),  a = |psi|, averaged over the 4 diagonals.
    Returns r, C_full, C_wave, C_vort, D (density overlap / N), G (full-field overlap / N)."""
    from scipy.ndimage import gaussian_filter
    n = psi.shape[0]
    if sigma_um > 0:
        s = sigma_um / dx_um; psi = gaussian_filter(psi.real, s) + 1j * gaussian_filter(psi.imag, s)
    a = np.abs(psi); rho = a ** 2
    x = (np.arange(n) - (n - 1) / 2) * dx_um
    inside = np.ones((n, n), bool) if box_um is None else (np.abs(x)[:, None] < box_um / 2) & (np.abs(x)[None, :] < box_um / 2)
    ok = inside & (rho > rho_cut * np.median(rho[inside]))
    k = 2 * np.pi * np.fft.fftfreq(n, dx_um); KX, KY = np.meshgrid(k, k, indexing="ij"); K2 = KX ** 2 + KY ** 2; K2[0, 0] = 1
    P = np.fft.fft2(psi); gx = np.fft.ifft2(1j * KX * P); gy = np.fft.ifft2(1j * KY * P)
    vx = np.where(ok, np.imag(np.conj(psi) * gx) / np.where(ok, rho, 1), 0); vy = np.where(ok, np.imag(np.conj(psi) * gy) / np.where(ok, rho, 1), 0)
    Th = -1j * (KX * np.fft.fft2(vx) + KY * np.fft.fft2(vy)) / K2; Th[0, 0] = 0      # grad theta_w = curl-free part of v
    th_w = np.fft.ifft2(Th).real
    u = np.where(ok, psi / np.where(ok, a, 1), 0)                                     # e^{i phi}
    aw = np.where(ok, a, 0); ew = np.exp(1j * th_w); imax = int(rmax_um / (dx_um * np.sqrt(2)))
    D = _corr(aw.astype(complex), imax)
    C_full = _corr(aw * u, imax) / D; C_w = _corr(aw * ew, imax) / D; C_v = _corr(aw * u * np.conj(ew), imax) / D
    G = _corr(psi, imax) / rho.sum()
    return np.arange(imax + 1) * dx_um * np.sqrt(2), C_full, C_w, C_v, D / rho.sum(), G


def two_time_overlap(psi_late, psi_early, dx_um, d_um):
    """|G2|^2 averaged over the 4 kick diagonals: G2(d) = sum_x psi_late*(x) psi_early(x - d e) / N, d along each diagonal,
    linearly interpolated between grid diagonal shifts. This is the grating amplitude when the kicked atoms carry the field of
    the kick time (psi_early, displaced ballistically by d = v s) and the rest has evolved to psi_late."""
    n = psi_late.shape[0]; m = 2 * n
    C = np.fft.ifft2(np.conj(np.fft.fft2(psi_late, s=(m, m))) * np.fft.fft2(psi_early, s=(m, m)))   # C[e] = sum psi_late*(x) psi_early(x+e)
    N = np.sqrt((np.abs(psi_late) ** 2).sum() * (np.abs(psi_early) ** 2).sum())
    f = d_um / (dx_um * np.sqrt(2)); i0 = int(np.floor(f)); w = f - i0; out = []
    for sx, sy in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        g = [C[(-sx * i) % m, (-sy * i) % m] for i in (i0, i0 + 1)]                                  # e = -d
        out.append(abs((1 - w) * g[0] + w * g[1]) ** 2)
    return np.mean(out) / N ** 2


def kicked_overlap(frames, dt_ms, dx_um, v_um_ms, s_steps, box_um=24.0, mu_rate=None, fock=2.0):
    """Physical model of the kick readout. frames[m] = psi at tau + m*dt (m = 0..max(s_steps)), on the same grid.
    The kicked atoms start at x - d with the field of the kick time and fly along each diagonal e at v; on the way their
    phase advances by fock * g n(path)/hbar (fock = 2: Hartree + exchange for atoms far above the condensate); the atoms
    they meet at x have evolved in place (frames[m]). For each s = m*dt in s_steps:
        G(s) = sum_x psi*(x, tau+s) psi(x - v s e, tau) exp(-i fock (mu_rate/nbar) int_0^s dn(x - v (s-s') e, tau+s') ds')
    normalised by sqrt(N(tau) N(tau+s)); mu_rate = g nbar / hbar in rad/ms (None: no mean-field phase -> plain two-time).
    Returns <|G(s)|^2> over the 4 diagonals for each s.
    SUPERSEDED by readout_diag.path_model (frames every 20 us, density low-pass filtered in k-space), which reproduces the
    measured coherence. This version over-dephased by 10-100x on the 0.1 ms twin frames; probable cause (not verified): the
    unfiltered density keeps the pump-lattice modulation, whose phase is aliased at 0.1 ms sampling."""
    n = frames[0].shape[0]; m2 = 2 * n
    k = 2 * np.pi * np.fft.fftfreq(m2, dx_um); KX, KY = np.meshgrid(k, k, indexing="ij")
    pad = lambda a: np.pad(a, ((0, n), (0, n)))
    x = (np.arange(n) - (n - 1) / 2) * dx_um; inside = (np.abs(x)[:, None] < box_um / 2) & (np.abs(x)[None, :] < box_um / 2)
    dens = [np.abs(f) ** 2 for f in frames]; nbar = np.mean([d[inside].mean() for d in dens])
    dn = [pad(np.where(inside, d - nbar, 0.0)) for d in dens]
    shift = lambda a, sx, sy: np.fft.ifft2(np.fft.fft2(a) * np.exp(-1j * (KX * sx + KY * sy)))   # a(x - (sx, sy))
    out = []
    for m in s_steps:
        s = m * dt_ms; late = pad(frames[m]); early = pad(frames[0]); res = []
        N = np.sqrt((np.abs(frames[0]) ** 2).sum() * (np.abs(frames[m]) ** 2).sum())
        for ex, ey in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
            e = np.array([ex, ey]) / np.sqrt(2); d = v_um_ms * s * e
            ph = np.zeros((m2, m2))
            if mu_rate is not None and m > 0:
                for q in range(m + 1):                                  # trapezoid over s' = q*dt; kicked atom at x - v (s - s') e
                    w = 0.5 if q in (0, m) else 1.0; back = v_um_ms * (s - q * dt_ms) * e
                    ph += w * dt_ms * shift(dn[q], *back).real
                ph *= fock * mu_rate / nbar
            res.append(abs((np.conj(late) * shift(early, *d) * np.exp(-1j * ph)).sum()) ** 2 / N ** 2)
        out.append(np.mean(res))
    return np.array(out)


HBAR_M = 1.054571817e-34 / 1.443160648e-25 * 1e9      # hbar/m of 87Rb in um^2/ms (0.731)

def freeflight_overlap(psi_kick, psi_late, dx_um, v_um_ms, s_ms):
    """Kick readout model with the kicked atoms in free flight: kicked field at tau+s = free evolution (no interactions) of the
    kick-time field over s, displaced by v s along each diagonal; it interferes with the full field psi_late = psi(tau+s).
    G(s) = sum_x psi_late*(x) [U_free(s) psi_kick](x - v s e) / sqrt(N N'); returns <|G|^2> over the 4 diagonals.
    Tested and rejected: it does not reproduce the readout (see README 5.6)."""
    n = psi_kick.shape[0]; m2 = 2 * n
    k = 2 * np.pi * np.fft.fftfreq(m2, dx_um); KX, KY = np.meshgrid(k, k, indexing="ij")
    F = np.fft.fft2(psi_kick, s=(m2, m2)) * np.exp(-0.5j * HBAR_M * (KX ** 2 + KY ** 2) * s_ms)
    L = np.pad(psi_late, ((0, n), (0, n))); N = np.sqrt((np.abs(psi_kick) ** 2).sum() * (np.abs(psi_late) ** 2).sum()); out = []
    for ex, ey in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        d = v_um_ms * s_ms * np.array([ex, ey]) / np.sqrt(2)
        kf = np.fft.ifft2(F * np.exp(-1j * (KX * d[0] + KY * d[1])))
        out.append(abs((np.conj(L) * kf).sum()) ** 2 / N ** 2)
    return np.mean(out)

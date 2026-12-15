"""
Persistence exponent theta(T) and Bray's eq. (53):  theta = pi rho_s(T) / (kB T).

With rho_s = hbar^2 n_s / m this is  theta = n_s lambda_T^2 / 2,  so at the BKT jump
(n_s lambda_T^2 = 4) theta -> 2, and theta -> inf as T -> 0.

Usage in a notebook
-------------------
    from bray_persistence import *

    results = []
    for i, cfg in enumerate(configs):
        ...                                         # load_alpha, run_persistence as before
        res = analyse_persistence(P["t_last"], T_nK=T*5, t_min=t_min, t_total=t_total,
                                  t1=cfg["t1"], t2=cfg["t2"], color=f"C{i}")
        results.append(res)
        plot_survival(res, ax)                      # data + fit + 68% band, all one colour
    legend_by_temperature(ax, results)

    ns = {25: ..., 50: ..., 100: ...}               # 2D superfluid density (m^-2), keyed by T in nK
    plot_implied_ns(results, ns=ns)                 # (a) 2*theta vs T, BKT line at 4
    plot_theta_vs_bray(results, ns)                 # (b) theta_fit vs n_s lambda^2 / 2
    plot_collapse(results, ns)                      # (c) [P/P(t0)]^(1/theta_Bray) vs t/t0
    plot_theta_vs_T(results, T_BKT=None, ns=ns)     # theta(T) model with both limits

Every plot function takes an optional `ax` and returns it. Mass defaults to 87Rb (`m=` to change).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import h, k as kB, atomic_mass
from scipy.optimize import curve_fit

M_RB87 = 87 * atomic_mass

__all__ = [
    "M_RB87", "lam2", "theta_bray", "theta_model",
    "fit_powerlaw", "analyse_persistence", "fit_theta_model",
    "plot_survival", "legend_by_temperature",
    "plot_implied_ns", "plot_theta_vs_bray", "plot_collapse", "plot_theta_vs_T",
    "g1_radial", "fit_eta", "ns_from_eta", "ns_from_currents", "plot_g1",
]


# ---- physics ----------------------------------------------------------------------------
def lam2(T_nK, m=M_RB87):
    """Thermal de Broglie wavelength squared (m^2), lambda_T = h / sqrt(2 pi m kB T)."""
    return h**2 / (2 * np.pi * m * kB * np.asarray(T_nK) * 1e-9)


def theta_bray(T_nK, ns_2d, m=M_RB87):
    """Bray eq. (53): theta = pi rho_s / kB T = n_s lambda_T^2 / 2.  ns_2d in m^-2."""
    return ns_2d * lam2(T_nK, m) / 2


def theta_model(T, T_BKT, r):
    """theta(T) for rho_s falling linearly from r*rho_s(T_BKT) at T=0 to rho_s(T_BKT).
    -> inf for T -> 0, -> 2 at T_BKT for any r >= 1; r = 1 is the lower bound 2 T_BKT/T."""
    return 2 * r * T_BKT / np.asarray(T) - 2 * (r - 1)


# ---- persistence analysis --------------------------------------------------------------
def fit_powerlaw(t, S, S_err, t1, t2):
    """Fit log S = -theta log t + c on t1 <= t <= t2. Returns theta, fit error, polyfit coeffs."""
    m = (t >= t1) & (t <= t2) & (S > 0)
    x, y = np.log(t[m]), np.log(S[m])
    w = None
    if S_err is not None:
        sig_y = S_err[m] / S[m]
        w = 1 / np.where(sig_y > 0, sig_y, np.nan)
        w = np.where(np.isfinite(w), w, np.nanmax(w))
    p, cov = np.polyfit(x, y, 1, w=w, cov="unscaled" if w is not None else True)
    return -p[0], np.sqrt(cov[0, 0]), p


def analyse_persistence(t_last, T_nK, t_min, t_total, t1, t2, n_boot=1000, n_grid=120,
                        seed=0, color=None, survival=None, verbose=True):
    """Survival curve, power-law fit and bootstrap over runs for one temperature.

    t_last : P["t_last"] from run_persistence (NaN = dropped, inf = censored).
    Returns a dict with theta, errors, the curve and the bootstrap band, used by all plots.
    """
    if survival is None:
        from torchgpe_v2.aging.persist_ import survival
    rng = np.random.default_rng(seed)
    t_last = np.asarray(t_last, float)
    t_last = t_last[~np.isnan(t_last)]
    t_grid = np.geomspace(t_min, t_total, n_grid)

    S, S_err = survival(t_last, t_grid)
    theta, theta_fit_err, p = fit_powerlaw(t_grid, S, S_err, t1, t2)

    th_b, p_b = [], []
    for _ in range(n_boot):
        tb = rng.choice(t_last, size=len(t_last), replace=True)
        Sb, _ = survival(tb, t_grid)
        if ((t_grid >= t1) & (t_grid <= t2) & (Sb > 0)).sum() >= 3:
            th, _, pb = fit_powerlaw(t_grid, Sb, None, t1, t2)
            th_b.append(th); p_b.append(pb)
    th_b, p_b = np.array(th_b), np.array(p_b)
    theta_err = th_b.std()
    lo, hi = np.percentile(th_b, [16, 84])

    tt = np.geomspace(t1, t2, 100)
    curves = np.exp(p_b[:, 0][:, None] * np.log(tt)[None, :] + p_b[:, 1][:, None])
    band_lo, band_hi = np.percentile(curves, [16, 84], axis=0)

    t_fin = t_last[np.isfinite(t_last)]
    show = (S > 0) & (t_grid <= t2)

    if verbose:
        print(f"T={T_nK} nK: theta = {theta:.3f} ± {theta_err:.3f}  "
              f"(fit ± {theta_fit_err:.3f}; bootstrap 68% {lo:.3f} … {hi:.3f}); "
              f"runs {len(t_last)}, censored {np.isinf(t_last).sum()}")

    return dict(T_nK=T_nK, theta=theta, theta_err=theta_err, theta_fit_err=theta_fit_err,
                theta_lo=lo, theta_hi=hi, p=p, t1=t1, t2=t2, color=color,
                t=t_grid[show], S=S[show], S_err=S_err[show],
                tt=tt, band_lo=band_lo, band_hi=band_hi,
                mean_t=t_fin.mean(), mean_t_err=t_fin.std(ddof=1) / np.sqrt(len(t_fin)),
                n_runs=len(t_last), n_censored=int(np.isinf(t_last).sum()))


def fit_theta_model(results, T_BKT=None):
    """Fit theta_model to the results. Fits (T_BKT, r) or only r if T_BKT (nK) is given.
    Returns (T_BKT, r, cov)."""
    T = np.array([r["T_nK"] for r in results], float)
    th = np.array([r["theta"] for r in results])
    e = np.array([r["theta_err"] for r in results])
    if T_BKT is None:
        p, cov = curve_fit(theta_model, T, th, sigma=e, absolute_sigma=True,
                           p0=[1.1 * T.max(), 1.5], bounds=([T.max(), 1], [10 * T.max(), 50]))
        return p[0], p[1], cov
    p, cov = curve_fit(lambda T_, r: theta_model(T_, T_BKT, r), T, th, sigma=e,
                       absolute_sigma=True, p0=[1.5], bounds=([1], [50]))
    return T_BKT, p[0], np.diag([0.0, cov[0, 0]])


# ---- plots ------------------------------------------------------------------------------
def _ax(ax, figsize=(7, 5)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _color(res, i):
    return res["color"] if res.get("color") is not None else f"C{i}"


def plot_survival(res, ax=None, i=0, mean_line=True):
    """P(t) with error bars, fit line and 68% bootstrap band, all in one colour.
    Stores the errorbar/line handles in res for legend_by_temperature."""
    ax = _ax(ax, (12, 6))
    c = _color(res, i)
    if mean_line:
        ax.axvline(res["mean_t"], color=c, ls="--", lw=1.2)
    res["_h_data"] = ax.errorbar(res["t"], res["S"], res["S_err"], fmt="o", ms=3, color=c, alpha=0.7)
    ax.fill_between(res["tt"], res["band_lo"], res["band_hi"], color=c, alpha=0.25, lw=0)
    res["_h_fit"], = ax.plot(res["tt"], np.exp(np.polyval(res["p"], np.log(res["tt"]))),
                             "-", color=c, lw=2)
    ax.set(xscale="log", yscale="log", xlabel="t (ms since quench)", ylabel=r"$P(t)$")
    return ax


def legend_by_temperature(ax, results, **kw):
    """One column per temperature: T label on top, theta below."""
    handles, labels = [], []
    for r in results:
        handles += [r["_h_data"], r["_h_fit"]]
        labels += [f"T={r['T_nK']} nK", rf"$\theta={r['theta']:.2f}\pm{r['theta_err']:.2f}$"]
    ax.legend(handles, labels, ncol=len(results), **kw)
    return ax


def plot_implied_ns(results, ax=None, ns=None, m=M_RB87):
    """(a) Model-free check: 2*theta = n_s lambda^2 implied by eq. (53), vs T, with BKT line at 4."""
    ax = _ax(ax)
    for i, r in enumerate(results):
        ax.errorbar(r["T_nK"], 2 * r["theta"], 2 * r["theta_err"], fmt="o", ms=7, capsize=3,
                    color=_color(r, i))
    ax.axhline(4, color="k", ls="--", lw=1.2, label=r"BKT: $n_s\lambda_T^2=4$ ($\theta=2$)")
    if ns is not None:
        T = [r["T_nK"] for r in results]
        ax.plot(T, [ns[t] * lam2(t, m) for t in T], "kx", ms=9, label=r"measured $n_s\lambda_T^2$")
    ax.set(xlabel="T (nK)", ylabel=r"$2\theta = n_s\lambda_T^2$ (implied by eq. 53)", yscale="log")
    ax.legend()
    return ax


def plot_theta_vs_bray(results, ns, ax=None, m=M_RB87):
    """(b) Fitted theta vs Bray prediction n_s lambda^2 / 2; should lie on y = x."""
    ax = _ax(ax)
    pred = np.array([theta_bray(r["T_nK"], ns[r["T_nK"]], m) for r in results])
    meas = np.array([r["theta"] for r in results])
    for i, (r, tp) in enumerate(zip(results, pred)):
        ax.errorbar(tp, r["theta"], r["theta_err"], fmt="o", ms=7, capsize=3, color=_color(r, i),
                    label=f"T={r['T_nK']} nK")
    lim = [0.9 * min(pred.min(), meas.min()), 1.1 * max(pred.max(), meas.max())]
    ax.plot(lim, lim, "k--", lw=1.2, label=r"$\theta=\pi\rho_s/k_BT$")
    ax.set(xlabel=r"$\pi\rho_s(T)/k_BT = n_s\lambda_T^2/2$", ylabel=r"$\theta$ (fit)",
           xlim=lim, ylim=lim)
    ax.legend()
    return ax


def plot_collapse(results, ns=None, ax=None, m=M_RB87, theta=None, t0=None, x_min=1.0, figsize=(8, 5), figname=None):
    """(c) [P(t)/P(t0)]^(1/theta) vs t/t0; collapses onto (t/t0)^-1 if theta is right.

    t0 is a reference time inside the power-law regime. Default: the start of each fit
    window (res["t1"]); pass a dict {T_nK: t0_ms} to choose your own. Only points with
    t/t0 >= x_min are drawn (x_min=None shows everything).
    theta per result: from `theta` dict {T_nK: value} if given, else Bray from `ns`."""

    fig, ax = plt.subplots(figsize=figsize)
    ax = _ax(ax)
    for i, r in enumerate(results):
        T = r["T_nK"]
        tp = theta[T] if theta is not None else theta_bray(T, ns[T], m)
        t_ref = t0[T] if t0 is not None else r["t1"]
        logP0 = np.interp(np.log(t_ref), np.log(r["t"]), np.log(r["S"]))
        x = r["t"] / t_ref
        y = np.exp((np.log(r["S"]) - logP0) / tp)
        yerr = y * (r["S_err"] / r["S"]) / tp
        keep = x >= x_min if x_min is not None else np.ones_like(x, bool)
        ax.errorbar(x[keep], y[keep], yerr[keep], fmt="o", ms=3, alpha=0.7,
                    color=_color(r, i), label=f"T={T} nK")
    xx = np.geomspace(*ax.get_xlim(), 50)
    ax.plot(xx, 1 / xx, "k--", lw=1.2, label=r"$(t/t_0)^{-1}$")
    ax.set(xscale="log", yscale="log", xlabel=r"$t/t_0$", ylabel=r"$[P(t)/P(t_0)]^{1/\tilde{\theta}}$")
    ax.legend()
    if figname is not None:
        plt.tight_layout()
        plt.savefig(f'../figs/{figname}')
    return ax


def plot_theta_vs_T(results, T_BKT=None, ns=None, ax=None, m=M_RB87):
    """theta vs T/T_BKT with theta_model (-> inf at T=0, -> 2 at T_BKT) and the 2 T_BKT/T bound.
    T_BKT in nK; None = fit it together with r."""
    ax = _ax(ax)
    Tb, r, _ = fit_theta_model(results, T_BKT)
    TT = np.linspace(0.04 * Tb, Tb, 300)
    ax.plot(TT / Tb, theta_model(TT, Tb, r), "k-", lw=1.5,
            label=rf"$2r\,T_{{BKT}}/T-2(r-1)$, $r={r:.2f}$, $T_{{BKT}}={Tb:.0f}$ nK")
    ax.plot(TT / Tb, 2 * Tb / TT, "k:", lw=1.2, label=r"bound $2T_{BKT}/T$ ($r=1$)")
    ax.axhline(2, color="grey", ls="--", lw=1, label=r"$\theta(T_{BKT})=2$")
    for i, res in enumerate(results):
        ax.errorbar(res["T_nK"] / Tb, res["theta"], res["theta_err"], fmt="o", ms=7, capsize=3,
                    color=_color(res, i), label=f"T={res['T_nK']} nK")
    if ns is not None:
        T = np.array([res["T_nK"] for res in results])
        ax.plot(T / Tb, [theta_bray(t, ns[t], m) for t in T], "kx", ms=9, label=r"$n_s\lambda_T^2/2$")
    ax.set(xlabel=r"$T/T_{BKT}$", ylabel=r"$\theta$", yscale="log", xlim=(0, 1.05), ylim=(1.5, None))
    ax.legend(fontsize=9)
    return ax


# ---- superfluid density from equilibrium GPE snapshots ----------------------------------
# Both routines take psi with shape (n_samples, Ny, Nx) (or (Ny, Nx)) on a uniform periodic
# grid with spacing dx (m). Use late-time, equilibrated snapshots (several runs and/or times).
#
#  1) via g1:   g1(r) ~ r^(-eta),  eta = 1/(n_s lambda_T^2)  =>  theta_Bray = 1/(2 eta)
#               Needs no normalisation of psi, only T. BKT: eta = 1/4  <->  theta = 2.
#  2) via currents: n_n/n = lim_{k->0} <|J_T(k)|^2> / <|J_L(k)|^2>,  n_s = n (1 - n_n/n)
#               Needs |psi|^2 in m^-2 (or pass n). Independent check of (1).

def _as_samples(psi):
    psi = np.asarray(psi)
    return psi[None] if psi.ndim == 2 else psi


def g1_radial(psi, dx):
    """Azimuthally averaged first-order coherence g1(r) = <psi*(x) psi(x+r)> / <|psi|^2>.
    Returns r (m), g1(r) up to half the box."""
    psi = _as_samples(psi)
    _, Ny, Nx = psi.shape
    pk = np.fft.fft2(psi, axes=(-2, -1))
    C = np.fft.ifft2(np.abs(pk) ** 2, axes=(-2, -1)).real.mean(0) / (Nx * Ny)
    C /= C[0, 0]
    y = np.fft.fftfreq(Ny) * Ny
    x = np.fft.fftfreq(Nx) * Nx
    R = np.hypot(*np.meshgrid(y, x, indexing="ij"))
    rbin = np.rint(R).astype(int)
    rmax = min(Nx, Ny) // 2
    m = rbin < rmax
    g1 = np.bincount(rbin[m], C[m]) / np.bincount(rbin[m])
    return np.arange(rmax) * dx, g1


def fit_eta(r, g1, r_min, r_max):
    """Fit g1 ~ r^-eta on r_min <= r <= r_max (m). Pick r_min a few healing lengths,
    r_max well below L/2 (finite-size bends g1 up near L/2). Returns eta, fit error."""
    m = (r >= r_min) & (r <= r_max) & (g1 > 0)
    p, cov = np.polyfit(np.log(r[m]), np.log(g1[m]), 1, cov=True)
    return -p[0], np.sqrt(cov[0, 0])


def ns_from_eta(eta, T_nK, m=M_RB87):
    """n_s (m^-2) from the g1 exponent: n_s lambda_T^2 = 1/eta."""
    return 1 / (eta * lam2(T_nK, m))


def ns_from_currents(psi, dx, n=None, n_kmin=3):
    """Superfluid density from transverse vs longitudinal current fluctuations.
    Averages the ratio over the n_kmin smallest nonzero |k| shells. Returns n_s, n_s/n, n."""
    psi = _as_samples(psi)
    _, Ny, Nx = psi.shape
    ky = 2 * np.pi * np.fft.fftfreq(Ny, dx)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, dx)
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    pk = np.fft.fft2(psi, axes=(-2, -1))
    dpx = np.fft.ifft2(1j * KX * pk, axes=(-2, -1))
    dpy = np.fft.ifft2(1j * KY * pk, axes=(-2, -1))
    jx = np.imag(np.conj(psi) * dpx)                  # hbar/m dropped: cancels in the ratio
    jy = np.imag(np.conj(psi) * dpy)
    Jx, Jy = np.fft.fft2(jx, axes=(-2, -1)), np.fft.fft2(jy, axes=(-2, -1))
    K = np.hypot(KX, KY)
    Ks = np.where(K > 0, K, 1)
    JL = (KX * Jx + KY * Jy) / Ks
    JT = (KX * Jy - KY * Jx) / Ks
    SL, ST = (np.abs(JL) ** 2).mean(0), (np.abs(JT) ** 2).mean(0)
    shells = np.unique(np.round(K[K > 0] / K[K > 0].min(), 6))[:n_kmin]
    sel = np.isin(np.round(K / K[K > 0].min(), 6), shells) & (K > 0)
    nn_frac = ST[sel].sum() / SL[sel].sum()
    if n is None:
        n = (np.abs(psi) ** 2).mean()
    return n * (1 - nn_frac), 1 - nn_frac, n


def plot_g1(r, g1, r_min=None, r_max=None, eta=None, ax=None, label=None, color=None):
    """log-log g1(r), with the fit window and fitted power law if given."""
    ax = _ax(ax)
    ax.plot(r[1:] * 1e6, g1[1:], "o", ms=3, color=color, label=label)
    if r_min is not None and r_max is not None:
        ax.axvspan(r_min * 1e6, r_max * 1e6, color=color or "grey", alpha=0.1)
        if eta is not None:
            m = (r >= r_min) & (r <= r_max)
            c = np.exp(np.mean(np.log(g1[m]) + eta * np.log(r[m])))
            ax.plot(r[m] * 1e6, c * r[m] ** -eta, "-", color=color or "k", lw=2,
                    label=rf"$\eta={eta:.3f}$ $\Rightarrow$ $\theta_{{Bray}}={1/(2*eta):.2f}$")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xscale="log", yscale="log", xlabel=r"r ($\mu$m)", ylabel=r"$g_1(r)$")
    ax.legend()
    return ax
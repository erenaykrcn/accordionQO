"""
Persistence from the cavity trace: time at which |alpha|^2 settles at its final level.

Per run:
  f       = median-filtered |alpha|^2 (window med_ms)
  a_end   = given number (alpha_end), or the mean of f over the last final_avg_frac of the
            trace (window >= sigma_min_len_ms), per run (end_mode="run") or the median over
            runs (end_mode="ensemble")
  band    = given half-width, or n_sigma * sigma, sigma = std of f over that final window
            (per run, or the median over runs for end_mode="ensemble")
  t_touch = first time >= t_min at which f enters [a_end - band, a_end + band] and then
            stays inside for at least hold_ms
Status:
  'ok'      settled within the analysis window
  'before'  already settled at t_min (t_touch <= t_min, left-censored)
  'never'   never settles (still above a_end at the end, e.g. a vortex left): dropped from
            S(t) (excluded_as="drop", default) or counted as surviving beyond t_end
            (excluded_as="censor"; unbiased)
Persistence: S(t) = P(t_touch > t), t measured from the quench.
"""

import sys
sys.path.append("../../")
from torchgpe_v2.aging.alpha_steps import median_smooth, window_mask

import numpy as np
import matplotlib.pyplot as plt


# =============================================================================================
# core
# =============================================================================================
def final_window(t, final_avg_frac, min_len_ms=0.0):
    """Last final_avg_frac of the trace, but at least min_len_ms long."""
    t_end = t[-1]
    t0 = t_end - max(final_avg_frac * t_end, min_len_ms)
    return t >= t0, t0


def first_settle(t, f, lo, hi, hold_ms, t_min=None):
    """First index i (t[i] >= t_min) such that lo <= f <= hi on [t[i], t[i] + hold_ms].
    Returns (index or None, settled_already_at_t_min)."""
    inside = (f >= lo) & (f <= hi)
    i0 = 0 if t_min is None else int(np.searchsorted(t, t_min))
    n_hold = max(1, int(round(hold_ms / (t[1] - t[0]))))
    # run length of consecutive 'inside' samples starting at each index (computed backwards)
    run = np.zeros(len(f) + 1, int)
    for i in range(len(f) - 1, -1, -1):
        run[i] = run[i + 1] + 1 if inside[i] else 0
    run = run[:-1]
    # a run that reaches the end of the trace also counts as settled even if shorter than hold
    ok = (run >= n_hold) | (run == len(f) - np.arange(len(f)))
    ok[:i0] = False
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return None, False
    i = idx[0]
    return i, (i == i0)


def run_persistence(t, A, med_ms=40.0, t_min=None, alpha_end=None, final_avg_frac=0.05,
                    end_mode="run", band=None, n_sigma=3.0, hold_ms=None, avg_ms=0.0,
                    excluded_as="drop", sigma_min_len_ms=None):
    """
    t: (Nt,) ms since quench;  A: (R, Nt) raw |alpha|^2.
    alpha_end : float, or None -> mean of the filtered trace over the last final_avg_frac
    end_mode  : "run" (each run its own final level) or "ensemble" (one level for all runs);
                ignored if alpha_end is given
    band      : half-width of the settle band; None -> n_sigma * sigma of the final window
    hold_ms   : how long the trace must stay in the band; default 2 * med_ms
    sigma_min_len_ms : the window used for the final level / sigma is at least this long
                (default 3 * med_ms). A window shorter than the median filter makes sigma
                far too small, because the filtered trace barely moves inside it.
    end_mode="ensemble" uses the median and MAD of the per-run final levels, so runs that
    still carry a vortex at the end do not shift or widen the band.
    """
    hold_ms = 2 * med_ms if hold_ms is None else hold_ms
    sigma_min_len_ms = 3 * med_ms if sigma_min_len_ms is None else sigma_min_len_ms
    F = np.array([median_smooth(t, a, med_ms, avg_ms) for a in A])
    fw, t0 = final_window(t, final_avg_frac, sigma_min_len_ms)
    lv = F[:, fw].mean(1)                       # per-run final level
    sg = F[:, fw].std(1)                        # per-run final spread

    if alpha_end is not None:
        a_end = np.full(len(F), float(alpha_end))
        s_end = np.full(len(F), np.median(sg))
    elif end_mode == "ensemble":
        med_lv = np.median(lv)
        mad_lv = 1.4826 * np.median(np.abs(lv - med_lv))
        a_end = np.full(len(F), med_lv)
        s_end = np.full(len(F), np.sqrt(np.median(sg) ** 2 + mad_lv ** 2))
    else:
        a_end, s_end = lv, sg
    half = np.full(len(F), float(band)) if band is not None else n_sigma * s_end

    out = []
    for k, f in enumerate(F):
        lo, hi = a_end[k] - half[k], a_end[k] + half[k]
        i, already = first_settle(t, f, lo, hi, hold_ms, t_min)
        if i is None:
            status = "never"
            t_touch = np.inf if excluded_as == "censor" else np.nan
        elif already:
            status, t_touch = "before", t[i]
        else:
            status, t_touch = "ok", t[i]
        out.append(dict(f=f, a_end=a_end[k], lo=lo, hi=hi, t_touch=t_touch, status=status,
                        final_level=lv[k], final_sigma=sg[k], t0=t0))
    st = np.array([o["status"] for o in out])
    n_never = int((st == "never").sum())
    if n_never:
        print(f"{n_never}/{len(out)} runs never settle "
              f"({'dropped from' if excluded_as == 'drop' else 'counted as surviving in'} S(t))")
    return dict(traces=out, t_last=np.array([o["t_touch"] for o in out], float), status=st,
                params=dict(med_ms=med_ms, t_min=t_min, final_avg_frac=final_avg_frac,
                            end_mode=end_mode, alpha_end=alpha_end, band=band, n_sigma=n_sigma,
                            hold_ms=hold_ms, excluded_as=excluded_as))


# =============================================================================================
# survival
# =============================================================================================
def survival(t_last, t_grid):
    """S(t) = P(t_last > t). NaN (dropped) ignored; inf (censored) survives at every t."""
    tl = np.asarray(t_last, float)
    tl = tl[~np.isnan(tl)][:, None]
    S = (tl > t_grid[None, :]).mean(0)
    return S, np.sqrt(S * (1 - S) / max(1, len(tl)))


def fit_power_law(t, S, S_err, t_range):
    """Weighted fit of log S = -theta log t + c on t_range. Returns theta, err, poly."""
    m = (t >= t_range[0]) & (t <= t_range[1]) & (S > 0) & (S_err > 0)
    if m.sum() < 3:
        return np.nan, np.nan, None
    x, y = np.log(t[m]), np.log(S[m])
    w = S[m] / S_err[m]
    p, cov = np.polyfit(x, y, 1, w=w, cov="unscaled")
    return -p[0], np.sqrt(cov[0, 0]), p


# =============================================================================================
# plots
# =============================================================================================
def plot_trace_touch(t, a_raw, r, t_min=None, t_v=None, N_clean=None, title=""):
    """One run: raw / filtered, final level and band, final window, settle time."""
    m = window_mask(t, t_min, None)
    nrow = 2 if t_v is not None else 1
    fig, ax = plt.subplots(nrow, 1, figsize=(13, 3.2 * nrow + 0.5), sharex=True, squeeze=False)
    ax = ax[:, 0]
    ax[0].plot(t[m], a_raw[m], color="C0", alpha=0.2, lw=0.5)
    ax[0].plot(t[m], r["f"][m], color="C0", lw=2, label="median filtered")
    ax[0].axhspan(r["lo"], r["hi"], color="C1", alpha=0.3, label=r"$\alpha_{end}$ $\pm$ band")
    ax[0].axhline(r["a_end"], color="C1", lw=1)
    ax[0].axvspan(r["t0"], t[-1], color="0.85", alpha=0.6, label="final window")
    if np.isfinite(r["t_touch"]):
        ax[0].axvline(r["t_touch"], color="C3", lw=2.5, label=f"settles ({r['status']})")
    ax[0].set(ylabel=r"$|\alpha|^2$", title=f"{title}")
    ax[0].legend(fontsize=15, loc="lower left")
    if t_v is not None:
        mv = window_mask(t_v, t_min, None)
        ax[1].step(t_v[mv], N_clean[mv], where="post", color="C2", lw=2)
        if np.isfinite(r["t_touch"]):
            ax[1].axvline(r["t_touch"], color="C3", lw=2.5)
        ax[1].set(ylabel=r"$N_v$")
    ax[-1].set_xlabel("time since quench (ms)")
    fig.tight_layout()
    return fig


def plot_persistence(P, t_grid, fit_range=None, t_last_vortex=None, title=""):
    """(a) settle-time histogram; (b) S(t) log-log (+ fit); (c) lin-log; (d) S vs t/<t>;
    (e) optional check against the time N_v reaches its final value (from the states)."""
    tl, st = P["t_last"], P["status"]
    fin = np.isfinite(tl)
    S, Se = survival(tl, t_grid)
    mean_tl = tl[fin].mean() if fin.any() else np.nan
    below = np.flatnonzero(S <= 0.5)
    t_half = np.interp(0.5, S[::-1], t_grid[::-1]) if len(below) else np.nan
    n = 5 if t_last_vortex is not None else 4
    fig, ax = plt.subplots(1, n, figsize=(4.6 * n, 4.2))

    counts = {s: int((st == s).sum()) for s in ("ok", "before", "never")}
    ax[0].hist(tl[fin], bins=25, color="C0")
    ax[0].axvline(mean_tl, color="k", ls="--", label=rf"$\langle t\rangle$={mean_tl:.1f}")
    ax[0].set(xlabel="settle time (ms since quench)", ylabel="runs",
              title=", ".join(f"{k}:{v}" for k, v in counts.items()))
    ax[0].legend(fontsize=8)

    ok = S > 0
    ax[1].errorbar(t_grid[ok], S[ok], Se[ok], fmt=".", ms=3, color="C0")
    ax[1].axvline(mean_tl, color="k", ls="--", lw=1)
    if np.isfinite(t_half):
        ax[1].axvline(t_half, color="C2", ls=":", lw=1.5, label=rf"$t_{{1/2}}$={t_half:.1f}")
    if fit_range is not None:
        th, the, p = fit_power_law(t_grid, S, Se, fit_range)
        if p is not None:
            tt = np.geomspace(*fit_range, 50)
            ax[1].plot(tt, np.exp(np.polyval(p, np.log(tt))), "r-",
                       label=rf"$\theta = {th:.2f} \pm {the:.2f}$")
            ax[1].axvspan(*fit_range, color="r", alpha=0.07)
    ax[1].legend(fontsize=8)
    ax[1].set(xscale="log", yscale="log", xlabel="t (ms since quench)",
              ylabel=r"$S(t)=P(t_{settle}>t)$", title="persistence (log-log)")

    ax[2].errorbar(t_grid[ok], S[ok], Se[ok], fmt=".", ms=3, color="C0")
    ax[2].set(yscale="log", xlabel="t (ms)", title="lin-log: straight = exponential tail")

    ax[3].errorbar(t_grid[ok] / mean_tl, S[ok], Se[ok], fmt=".", ms=3, color="C0")
    ax[3].axvline(1, color="k", ls="--", lw=1)
    ax[3].set(xscale="log", yscale="log", xlabel=r"$t/\langle t\rangle$",
              title="scaled (compare temperatures here)")

    if t_last_vortex is not None:
        tv = np.asarray(t_last_vortex, float)
        both = fin & np.isfinite(tv)
        ax[4].scatter(tv[both], tl[both], s=12)
        if both.any():
            lim = [min(tv[both].min(), tl[both].min()), max(tv[both].max(), tl[both].max())]
            ax[4].plot(lim, lim, "k--", lw=1)
        d = tl[both] - tv[both]
        ax[4].set(xlabel=r"last-vortex time from $N_v$", ylabel=r"settle time from $|\alpha|^2$",
                  title=f"check: median offset {np.median(d) if len(d) else np.nan:+.1f} ms")
    fig.suptitle(title)
    fig.tight_layout()
    return fig, dict(S=S, S_err=Se, mean_t=mean_tl, t_half=t_half, counts=counts)
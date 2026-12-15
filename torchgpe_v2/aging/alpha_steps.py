"""
Leg 1: median-filter the cavity trace |alpha(t)|^2, detect discrete jumps, and show they
coincide with vortex losses N_v(t).

Typical use (see bottom of file / chat for the full notebook snippet):
    t_a, A = load_alpha(alphas_post_traces_E[T], t_total=700)
    compare_filters(t_a, A[0], med_ms=[2, 5, 10, 20], zoom=(300, 400))
    ...
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks


# =============================================================================================
# loading / helpers
# =============================================================================================
def load_alpha(traces, t_total, square=True):
    """traces[k] -> complex alpha(t). Returns t (ms) and |alpha|^2 as (R, Nt) (truncated to min len)."""
    L = min(len(a) for a in traces)
    A = np.array([np.asarray(a)[:L] for a in traces])
    A = np.abs(A) ** 2 if square else A.real
    return np.linspace(0, t_total, L), A


def _odd(n):
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


def _robust_std(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def window_mask(t, t_min=None, t_max=None):
    m = np.ones(len(t), bool)
    if t_min is not None:
        m &= t >= t_min
    if t_max is not None:
        m &= t <= t_max
    return m


# =============================================================================================
# 1. median filtering
# =============================================================================================
def median_smooth(t, a, med_ms, avg_ms=0.0):
    """
    Median filter of width med_ms (edge-preserving: a clean step stays a step), optionally
    followed by a short moving average avg_ms to remove the median's small staircase ripple.
    Filter the FULL trace and crop afterwards (no edge artifacts in the analysis window).
    """
    dt = t[1] - t[0]
    f = median_filter(np.asarray(a, float), size=_odd(med_ms / dt), mode="mirror")   # mirror: no bias at the trace ends
    if avg_ms > 0:
        f = uniform_filter1d(f, _odd(avg_ms / dt), mode="mirror")
    return f


def compare_filters(t, a, med_ms=(2, 5, 10, 20), avg_ms=0.0, zoom=None, t_min=None, t_max=None,
                    res_smooth_ms=1.0):
    """
    Raw vs median-filtered for several windows.
    Top: full window. Middle: zoom on a region with a step (choose 'zoom'=(t0,t1) in ms).
    Bottom: residual raw - filtered, smoothed over res_smooth_ms. It should be flat; a bump
    at a jump means the window is too wide and rounds off (eats) the step.
    """
    m = window_mask(t, t_min, t_max)
    cols = plt.cm.plasma(np.linspace(0.1, 0.85, len(med_ms)))
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=False)
    ax[0].plot(t[m], a[m], color="0.75", lw=0.5, label="raw")
    zm = window_mask(t, *zoom) if zoom else m
    ax[1].plot(t[zm], a[zm], color="0.75", lw=0.7)
    for w, c in zip(med_ms, cols):
        f = median_smooth(t, a, w, avg_ms)
        r = a - f
        ax[0].plot(t[m], f[m], color=c, lw=1.5, label=f"median {w} ms")
        ax[1].plot(t[zm], f[zm], color=c, lw=1.8)
        rs = uniform_filter1d(r, _odd(res_smooth_ms / (t[1] - t[0])), mode="nearest")
        ax[2].plot(t[zm], rs[zm], color=c, lw=1.2,
                   label=f"{w} ms: residual std {_robust_std(r[m]):.3g}")
    ax[0].set(ylabel=r"$|\alpha|^2$", title="raw vs median filtered")
    ax[0].legend(fontsize=8, ncol=len(med_ms) + 1)
    ax[1].set(ylabel=r"$|\alpha|^2$", title="zoom" + (f" {zoom} ms" if zoom else ""))
    ax[2].set(xlabel="time (ms)", ylabel="raw - filtered", title=f"residual smoothed over {res_smooth_ms} ms (zoom range): flat = no step eaten")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    return fig


# =============================================================================================
# 2. jump detection
# =============================================================================================
def step_statistic(t, f, win_ms):
    """D(t) = <f>_[t, t+win] - <f>_[t-win, t]  (two-sided window difference; a step of height
    h gives a triangular dip of depth h centered on the step)."""
    w = max(1, int(round(win_ms / (t[1] - t[0]))))
    c = np.concatenate([[0.0], np.cumsum(f)])
    D = np.full(len(f), np.nan)
    i = np.arange(w, len(f) - w)
    D[i] = (c[i + w] - c[i]) / w - (c[i] - c[i - w]) / w
    return D


def detect_jumps(t, f, win_ms, k_sigma=5.0, h_min=None, min_sep_ms=None, direction="down",
                 t_min=None, t_max=None):
    """
    Jumps = extrema of D(t) beyond threshold h = max(k_sigma * robust_std(D), h_min).
    The robust std (MAD) is dominated by the quiet stretches, so the threshold adapts to the
    noise level of each trace. direction: "down", "up" or "both".
    Returns dict(times, heights (signed), D, h).
    """
    D = step_statistic(t, f, win_ms)
    m = window_mask(t, t_min, t_max) & np.isfinite(D)
    h = k_sigma * _robust_std(D[m])
    if h_min is not None:
        h = max(h, h_min)
    dist = max(1, int(round((min_sep_ms or win_ms) / (t[1] - t[0]))))
    idx = []
    if direction in ("down", "both"):
        p, _ = find_peaks(np.where(m, -D, -np.inf), height=h, distance=dist)
        idx += list(p)
    if direction in ("up", "both"):
        p, _ = find_peaks(np.where(m, D, -np.inf), height=h, distance=dist)
        idx += list(p)
    idx = np.array(sorted(idx), int)
    return dict(times=t[idx], heights=D[idx], idx=idx, D=D, h=h)


# =============================================================================================
# 3. vortex events from N_v(t)
# =============================================================================================
def vortex_counts(states, count_fn, t_total, stride=1):
    """N_v on every 'stride'-th frame of one realization. count_fn(frame) -> int."""
    n = len(states)
    idx = np.arange(0, n, stride)
    return np.linspace(0, t_total, n)[idx], np.array([count_fn(states[i]) for i in idx], float)


def clean_counts_1d(N, med=3, monotone=False):
    """Remove single-frame detector flicker (median over 'med' frames). monotone=True forces
    N to be non-increasing (only if pair creation is negligible at this T)."""
    N = np.asarray(N, float)
    if med > 1:
        N = median_filter(N, size=_odd(med), mode="nearest")
    if monotone:
        N = np.minimum.accumulate(N)
    return np.rint(N).astype(int)


def vortex_events(t_v, N, t_min=None, t_max=None):
    """Times where the cleaned count changes; returns times (midpoint of the frame interval)
    and dN (negative = loss)."""
    d = np.diff(N)
    k = np.nonzero(d)[0]
    te = 0.5 * (t_v[k] + t_v[k + 1])
    m = window_mask(te, t_min, t_max)
    return te[m], d[k][m]


# =============================================================================================
# 4. per-realization figure
# =============================================================================================
def plot_realization(t, a_raw, f, jumps, t_v=None, N_raw=None, N_clean=None, ev=None,
                     t_min=None, t_max=None, title=""):
    m = window_mask(t, t_min, t_max)
    nrow = 3 if t_v is not None else 2
    fig, ax = plt.subplots(nrow, 1, figsize=(13, 2.6 * nrow + 1), sharex=True,
                           gridspec_kw=dict(height_ratios=[2, 1, 1.2][:nrow]))
    ax[0].plot(t[m], a_raw[m], color="C0", alpha=0.25, lw=0.5, label="raw")
    ax[0].plot(t[m], f[m], color="C0", lw=2, label="median filtered")
    for tj, hj in zip(jumps["times"], jumps["heights"]):
        ax[0].axvline(tj, color="C3", ls="--", lw=1)
        ax[0].annotate(f"{hj:+.2f}", (tj, np.nanmax(f[m])), color="C3", fontsize=7,
                       rotation=90, va="top", ha="right")
    ax[0].set(ylabel=r"$|\alpha|^2$", title=title)
    ax[0].legend(loc="upper right", fontsize=8)

    ax[1].plot(t[m], jumps["D"][m], color="k", lw=0.8)
    ax[1].axhline(-jumps["h"], color="C3", ls=":", lw=1)
    ax[1].axhline(jumps["h"], color="C3", ls=":", lw=1)
    ax[1].plot(jumps["times"], jumps["heights"], "v", color="C3")
    ax[1].set(ylabel="step statistic D")

    if t_v is not None:
        mv = window_mask(t_v, t_min, t_max)
        if N_raw is not None:
            ax[2].plot(t_v[mv], N_raw[mv], ".", color="0.6", ms=3, label="N_v raw")
        if N_clean is not None:
            ax[2].step(t_v[mv], N_clean[mv], where="post", color="C2", lw=2, label="N_v cleaned")
        if ev is not None:
            for te, dn in zip(*ev):
                ax[2].axvline(te, color="C2", ls="-", lw=1, alpha=0.6)
                ax[0].axvline(te, color="C2", ls="-", lw=3, alpha=0.25)   # vortex event, shaded
        ax[2].set(ylabel=r"$N_v$")
        ax[2].legend(loc="upper right", fontsize=8)
    ax[-1].set_xlabel("time (ms)")
    fig.tight_layout()
    return fig


# =============================================================================================
# 5. matching jumps <-> vortex events, summary over realizations
# =============================================================================================
def match_events(t_jumps, t_vort, tol_ms):
    """Greedy one-to-one matching by smallest |dt| within tol. Returns list of (i_jump, i_vort, lag)."""
    pairs = sorted(((abs(tj - tv), i, j) for i, tj in enumerate(t_jumps)
                    for j, tv in enumerate(t_vort) if abs(tj - tv) <= tol_ms))
    used_i, used_j, out = set(), set(), []
    for d, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i); used_j.add(j)
            out.append((i, j, t_jumps[i] - t_vort[j]))
    return out


def matching_summary(results, tol_ms, only_losses=True):
    """
    results: list of dicts with keys 'jumps' (from detect_jumps) and 'ev' (times, dN).
    Returns dict with recall (vortex events with a jump), precision (jumps with a vortex event),
    lags, and (jump height, dN) pairs.
    """
    n_j = n_v = n_m = 0
    lags, hd = [], []
    for r in results:
        tj, hj = r["jumps"]["times"], r["jumps"]["heights"]
        tv, dn = r["ev"]
        if only_losses:
            k = dn < 0
            tv, dn = tv[k], dn[k]
        mm = match_events(tj, tv, tol_ms)
        n_j += len(tj); n_v += len(tv); n_m += len(mm)
        for i, j, lag in mm:
            lags.append(lag); hd.append((hj[i], dn[j]))
    return dict(n_jumps=n_j, n_vortex_events=n_v, n_matched=n_m,
                recall=n_m / n_v if n_v else np.nan, precision=n_m / n_j if n_j else np.nan,
                lags=np.array(lags), height_dN=np.array(hd).reshape(-1, 2))


def plot_matching_summary(S, tol_ms, title=""):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    ax[0].bar(["vortex losses", "alpha jumps", "matched"],
              [S["n_vortex_events"], S["n_jumps"], S["n_matched"]], color=["C2", "C3", "C0"])
    ax[0].set_title(f"recall {S['recall']:.0%} (losses with a jump)\n"
                    f"precision {S['precision']:.0%} (jumps with a loss)")
    if len(S["lags"]):
        ax[1].hist(S["lags"], bins=np.linspace(-tol_ms, tol_ms, 31), color="C0")
        ax[1].axvline(np.median(S["lags"]), color="k", ls="--",
                      label=f"median {np.median(S['lags']):+.2f} ms")
        ax[1].legend()
    ax[1].set(xlabel=r"$t_{jump} - t_{vortex}$ (ms)", title="timing (matched pairs)")
    if len(S["height_dN"]):
        h, dn = S["height_dN"].T
        ax[2].scatter(dn + 0.08 * np.random.randn(len(dn)), h, s=12, alpha=0.6)
        for v in np.unique(dn):
            ax[2].plot(v, np.median(h[dn == v]), "k_", ms=25, mew=2)
        ax[2].set_xticks(np.unique(dn))
    ax[2].set(xlabel=r"$\Delta N_v$ (jittered)", ylabel="jump height in $|\\alpha|^2$",
              title="jump size vs number of vortices lost")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# =============================================================================================
# convenience: run everything for one realization
# =============================================================================================
def analyze_realization(t, a_raw, med_ms, win_ms, k_sigma=5.0, h_min=None, avg_ms=0.0,
                        direction="down", t_min=None, t_max=None,
                        t_v=None, N_raw=None, N_med=3, monotone=False):
    f = median_smooth(t, a_raw, med_ms, avg_ms)
    jumps = detect_jumps(t, f, win_ms, k_sigma, h_min, direction=direction, t_min=t_min, t_max=t_max)
    out = dict(f=f, jumps=jumps)
    if t_v is not None:
        N_clean = clean_counts_1d(N_raw, N_med, monotone)
        out.update(t_v=t_v, N_raw=N_raw, N_clean=N_clean,
                   ev=vortex_events(t_v, N_clean, t_min, t_max))
    return out
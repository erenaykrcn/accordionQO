"""Figure + kappa comparison of the persistence exponents, from persist_COND.pkl (persist_kappa.py)."""
import pickle, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import paths
from torchgpe_v2.aging.persist_ import survival, fit_power_law
D = paths.RESULTS; rng = np.random.default_rng(1); W = (3., 8.)
C = ["k160", "k150", "k130", "k100", "m100", "m180"]; P = {c: pickle.load(open(f"{D}/persist_{c}.pkl", "rb")) for c in C + ["long"]}
g = np.geomspace(2.5, 26.8, 200)
def th(x): S, e = survival(x, g); return fit_power_law(g, S, e, W)[0]
def bs(x, n=1000): return np.array([th(rng.choice(x, len(x))) for _ in range(n)])
print(f"theta, window {W} ms since quench, +- bootstrap; difference to k150 in units of its error")
B = {(c, k): bs(P[c]["out"][k]["t"]) for c in C + ["long"] for k in ("true", "step", "stepfloor")}
for c in C + ["long"]:
    print(f"{c:5s} n={len(P[c]['out']['true']['t'])} " + "   ".join(
        f"{k}: {th(P[c]['out'][k]['t']):.2f}+-{np.nanstd(B[c, k]):.2f} ({(th(P[c]['out'][k]['t'])-th(P['k150']['out'][k]['t']))/np.hypot(np.nanstd(B[c, k]), np.nanstd(B['k150', k])):+.1f}s, rho {P[c]['out'][k]['rho']:+.2f})"
        for k in ("true", "step", "stepfloor")))
fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
def draw(a, x, **k):
    S, e = survival(x, g); m = (S > 0) & (g < np.nanmax(x[np.isfinite(x)])); a.plot(g[m], S[m], lw=2, **k); return S, e, m
for a, k, ti in ((ax[0], "true", "True last vortex event"), (ax[1], "step", "Last light step (plateau fit, ≥ 1.5 photons)")):
    for i, c in enumerate(C):
        S, e, m = draw(a, P[c]["out"][k]["t"], color=f"C{i}", label=f"{c}: θ = {th(P[c]['out'][k]['t']):.2f} ± {np.nanstd(B[c, k]):.2f}")
        if c == "k150": a.fill_between(g[m], (S - e)[m], (S + e)[m], color=f"C{i}", alpha=.25, lw=0)
    a.set_title(ti); a.axvspan(*W, color="0.5", alpha=.08, lw=0)
for i, (k, lab) in enumerate((("true", "true last vortex"), ("step", "last step"), ("stepfloor", "last step, drift removed"), ("clean1", "settle, 1 ms median"), ("avg1", "settle, 1 ms average"), ("reach3", "reaches final level, 3 ms median"))):
    o = P["long"]["out"][k]; draw(ax[2], o["t"], color="k" if k == "true" else f"C{i}", label=f"{lab} (ρ = {o['rho']:.2f})")
ax[2].set_title("25 ms hold, κ = 150 kHz: different filters")
for a in ax: a.set(xscale="log", yscale="log", xlabel="t since the quench (ms)", xlim=(2.5, 27), ylim=(8e-3, 1.2)); a.legend(fontsize=8.5, loc="lower left"); a.set_xticks([3, 5, 10, 20], ["3", "5", "10", "20"]); a.minorticks_off()
ax[0].set_ylabel("P(t) = fraction of runs not yet settled"); fig.tight_layout(); fig.savefig(f"{D}/persistence.png", dpi=130)

# log-log figure with error bars and power-law fits
from matplotlib.ticker import NullLocator
fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), sharey=True)
def loglog(a, x, w, col, lab, mk="o"):
    tt = np.geomspace(2.5, np.nanmax(x[np.isfinite(x)]), 28); S, e = survival(x, tt); m = S > 0
    Sg, eg = survival(x, g); q, _, p = fit_power_law(g, Sg, eg, w)
    err = np.nanstd([fit_power_law(g, *survival(rng.choice(x, len(x)), g), w)[0] for _ in range(400)])
    a.errorbar(tt[m], S[m], np.minimum(e[m], .95 * S[m]), fmt=mk, ms=4.5, lw=1, color=col, alpha=.75, label=f"{lab}: θ = {q:.2f} ± {err:.2f}")
    u = np.geomspace(*w, 20); a.plot(u, np.exp(np.polyval(p, np.log(u))), color=col, lw=2.2)
    print(f"loglog {lab}, fit {w}: theta {q:.2f} +- {err:.2f}")
for i, c in enumerate(["k160", "k150", "k130", "k100"]): loglog(ax[0], P[c]["out"]["true"]["t"], W, f"C{i}", f"κ = {c[1:]} kHz")
for c, col in (("k150", "C1"), ("m100", "C4"), ("m180", "C5")): loglog(ax[1], P[c]["out"]["true"]["t"], W, col, f"κ = {c[1:]} kHz")
loglog(ax[2], P["long"]["out"]["true"]["t"], (6., 18.), "k", "true last vortex"); loglog(ax[2], P["long"]["out"]["step"]["t"], (6., 18.), "C1", "last light step", "s")
for a, ti, w in zip(ax, ("True last vortex, same pump", "True last vortex, same lattice depth", "25 ms hold, κ = 150 kHz"), (W, W, (6., 18.))):
    a.axvspan(*w, color="0.5", alpha=.08, lw=0); a.set(xscale="log", yscale="log", xlim=(2.4, 28), ylim=(8e-3, 1.3), title=ti, xlabel="t since the quench (ms)")
    a.set_xticks([3, 5, 10, 20], ["3", "5", "10", "20"]); a.xaxis.set_minor_locator(NullLocator()); a.legend(fontsize=10, loc="lower left")
ax[0].set_ylabel("P(t) = fraction of runs not yet settled"); fig.tight_layout(); fig.savefig(f"{D}/persistence_loglog.png", dpi=130)

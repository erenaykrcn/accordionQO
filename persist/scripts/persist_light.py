"""Log-log persistence with the light as probe, same pump, different kappa (light version of panel 1 of persistence_loglog.png).
Left: last downward light step >= 1.5 photons. Right: same after removing the common drift of the light.
Lines without markers: true last vortex. Fit from 4 ms, because the step fit cannot find a step before about 3.4 ms."""
import pickle, paths, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from torchgpe_v2.aging.persist_ import survival, fit_power_law
rng = np.random.default_rng(2); W = (4., 8.); g = np.geomspace(2.5, 11.8, 150); C = ["k160", "k150", "k130", "k100"]
P = {c: pickle.load(open(f"{paths.RESULTS}/persist_{c}.pkl", "rb"))["out"] for c in C}
fit = lambda x: fit_power_law(g, *survival(x, g), W)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True); print(f"theta from {W[0]:g}-{W[1]:g} ms; runs left at 4 / 6 / 8 ms")
for i, c in enumerate(C):
    for a, k in zip((None, *ax), ("true", "step", "stepfloor")):
        x = P[c][k]["t"]; q, _, p = fit(x); e = np.nanstd([fit(rng.choice(x, len(x)))[0] for _ in range(400)])
        print(f"{c} {k:9s} theta {q:5.2f} +- {e:.2f}   {[int((x > u).sum()) for u in (4, 6, 8)]}   rho(true) {P[c][k]['rho']:+.2f}")
        if a is None: continue
        S, _ = survival(P[c]["true"]["t"], g); m = S > 0; a.plot(g[m], S[m], color=f"C{i}", lw=1.3, alpha=.4)
        tt = np.geomspace(2.5, x.max(), 28); S, se = survival(x, tt); m = S > 0
        a.errorbar(tt[m], S[m], np.minimum(se[m], .95 * S[m]), fmt="s", ms=4.5, lw=1, color=f"C{i}", alpha=.8, label=f"κ = {c[1:]} kHz: θ = {q:.2f} ± {e:.2f}")
        S, _ = survival(x, g); u = g[(g >= W[0]) & (g <= W[1]) & (S > 0)]; a.plot(u, np.exp(np.polyval(p, np.log(u))), color=f"C{i}", lw=2.2)
for a, ti in zip(ax, ("Last light step (≥ 1.5 photons)", "Last light step, common drift removed")):
    a.axvspan(*W, color="0.5", alpha=.08, lw=0); a.set(xscale="log", yscale="log", xlim=(2.4, 12.5), ylim=(7e-4, 1.3), title=ti, xlabel="t since the quench (ms)")
    a.set_xticks([3, 5, 10], ["3", "5", "10"]); a.xaxis.set_minor_locator(NullLocator()); a.plot([], [], color="0.5", lw=1.3, alpha=.6, label="lines: true last vortex"); a.legend(fontsize=10, loc="lower left")
ax[0].set_ylabel("P(t) = fraction of runs not yet settled"); fig.tight_layout(); fig.savefig(f"{paths.RESULTS}/persistence_light.png", dpi=130)

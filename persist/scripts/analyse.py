"""Last light step vs kappa: table, bootstrap comparison with k150, figures.  usage: analyse.py COND ..."""
import sys, pickle, numpy as np, detect as d
from multiprocessing import Pool
from scipy.stats import mannwhitneyu, ks_2samp
from scipy.ndimage import median_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
conds = sys.argv[1:] or ["k150", "k130", "k160", "k100", "m100", "m180"]; rng = np.random.default_rng(0)

def truth(r):
    """last persistent loss: 1.1 ms median of the vortex count, last time it goes down"""
    k = median_filter(r["nv"].astype(int), 11, mode="nearest"); dn = np.flatnonzero(np.diff(k) < 0)
    return r["tv"][dn[-1] + 1] if len(dn) else np.nan

def boot(x, f, n=4000): return np.std([f(rng.choice(x, len(x))) for _ in range(n)])

if __name__ == "__main__":
    R = {}
    with Pool(20) as p:
        for c in conds: R[c] = p.map(d.prepare, d.load(c))
    light = {c: np.mean([r["light"][6000:].mean() for r in R[c]]) for c in conds}
    print(f"{'cond':6s} runs photons  N_end Dt/kHz | {'thr':>5s} step% mean+-sem   sd+-err    median | up%  | true last: mean sd median (n)")
    T = {}
    for c in conds:
        tt = np.array([truth(r) for r in R[c]]); T[c, "true"] = tt; tg = tt[np.isfinite(tt)]
        for name, thr in (("1.5", 1.5), ("2.5", 2.5), ("scal", 1.5 * light[c] / light["k150"])):
            t = np.array([d.last_down(r, thr) for r in R[c]]); T[c, name] = t; x = t[np.isfinite(t)]
            up = np.mean([any(s[1] > 0 for s in d.steps(r, thr)) for r in R[c]])
            if len(x) < 5: print(c, name, "too few steps", len(x)); continue
            print(f"{c:6s} {len(t):4d} {light[c]:6.1f} {np.mean([r['N'][-1] for r in R[c]]):6.0f} {np.mean([r['Dt'][6000:].mean() for r in R[c]])/1e3:6.0f} | "
                  f"{thr:5.2f} {100*len(x)/len(t):4.0f}  {x.mean():5.2f}+-{x.std(ddof=1)/len(x)**.5:4.2f} {x.std(ddof=1):5.2f}+-{boot(x, np.std):4.2f} {np.median(x):6.2f} | {100*up:3.0f} | "
                  f"{tg.mean():5.2f} {tg.std(ddof=1):5.2f} {np.median(tg):5.2f} ({len(tg)})")
    print("\ncompared with k150: difference of means +- error, Mann-Whitney p, KS p")
    for c in conds:
        if c == "k150": continue
        for name in ("1.5", "scal", "true"):
            a, b = (T[q, name][np.isfinite(T[q, name])] for q in (c, "k150"))
            if min(len(a), len(b)) < 5: continue
            e = np.hypot(a.std(ddof=1) / len(a)**.5, b.std(ddof=1) / len(b)**.5)
            print(f"{c:6s} {name:5s} {a.mean()-b.mean():+5.2f} +- {e:4.2f} ms   p_MW {mannwhitneyu(a, b).pvalue:.3g}  p_KS {ks_2samp(a, b).pvalue:.3g}   sd {a.std(ddof=1):.2f} vs {b.std(ddof=1):.2f}")
    print("\nk150: does the last light step coincide with a true vortex loss?")
    for c in conds:
        dt = T[c, "1.5"] - T[c, "true"]; ok = np.isfinite(dt); near = []
        for r, t in zip(R[c], T[c, "1.5"]):
            if np.isfinite(t):
                k = median_filter(r["nv"].astype(int), 5, mode="nearest"); ev = r["tv"][1:][np.diff(k) < 0]; near.append(len(ev) > 0 and np.abs(ev - t).min() <= 0.5)
        sh = [np.mean(np.abs(T[c, '1.5'][ok] - rng.permutation(T[c, 'true'][ok])) <= 0.5) for _ in range(500)]
        if ok.sum() > 4: print(f"{c:6s} |last step - last event| <= 0.5 ms: {100*np.mean(np.abs(dt[ok]) <= .5):.0f}% (shuffled {100*np.mean(sh):.0f}%), <= 1 ms {100*np.mean(np.abs(dt[ok]) <= 1):.0f}%; step within 0.5 ms of any loss: {100*np.mean(near):.0f}%")
    pickle.dump((T, light), open(f"{d.RESULTS}/result.pkl", "wb"))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for a, name, ti in zip(ax, ("1.5", "true"), ("Last light step (≥ 1.5 photons, downward)", "Last vortex event (simulation count)")):
        for i, c in enumerate(conds):
            x = T[c, name]; x = x[np.isfinite(x)]
            if len(x) < 5: continue
            a.scatter(x, i + rng.uniform(-.25, .25, len(x)), s=9, alpha=.35, color=f"C{i}", lw=0)
            a.errorbar(x.mean(), i, xerr=x.std(ddof=1), fmt="o", color="k", ms=6, capsize=4)
        a.set(title=ti, xlabel="Time after the quench (ms)", xlim=(0, 11.8)); a.set_yticks(range(len(conds)), conds); a.invert_yaxis() if a is ax[0] else None
    fig.tight_layout(); fig.savefig(f"{d.RESULTS}/last_event.png", dpi=140)
    fig, axs = plt.subplots(len(conds), 4, figsize=(18, 2.6 * len(conds)), sharex=True)
    for row, c in zip(axs, conds):
        for a, r in zip(row, R[c][:4]):
            n = len(r["y"]); t = np.arange(n) * 1e-3; a.plot(t[2360:], r["light"][2360:], color=".8", lw=.4); a.plot(t[2360:], median_filter(r["y"], 1001)[2360:], "C0", lw=1)
            b, lv = d.merge(r["yb"], r["b"], 1.5); a.stairs(lv, r["t0"] + np.array(b) * d.BIN, color="C3", lw=2, baseline=None)
            a2 = a.twinx(); a2.step(r["tv"], r["nv"], "k", where="post", lw=.8, alpha=.6); a2.set_ylim(-.3, 6); a.set_title(f"{c} s{r['seed']}", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{d.RESULTS}/examples.png", dpi=90)

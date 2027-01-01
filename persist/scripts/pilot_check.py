"""Does the batch reproduce the user's own stored run? And what do pilot conditions look like?"""
import os, glob, paths
os.environ.setdefault("PERSIST_RUNS", paths.PILOT)
import importlib; importlib.reload(paths)
import sys, h5py, numpy as np, detect as d
ref = glob.glob(f"{paths.REFERENCE}/*_s1010_*")[0]
with h5py.File(ref) as f: L0 = np.abs(f["cavity/alpha_post_quench"][:].ravel())**2
for c in sys.argv[1:]:
    for r in d.load(c):
        d.prepare(r); L = r["light"]
        m = f"max|diff to user's run| {np.abs(L - L0).max():.2e}" if r["seed"] == 1010 else ""
        print(c, r["seed"], m, "| light 2.5/5/8/11 ms", L[[2500, 5000, 8000, 11000]].round(1), "late order %.3f" % r["order"][8000:].mean(),
              "Dt %.0f kHz" % (r["Dt"][8000] / 1e3), "N_end %.0f" % r["N"][-1], "| steps", [(round(t, 2), round(j, 2)) for t, j, _ in d.steps(r, 1.5)],
              "raw", len(r["b"]) - 2, "| true last %.1f, left %d" % (r["t_true"], r["n_end"]))

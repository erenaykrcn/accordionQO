"""Number of finished runs per condition in PERSIST_RUNS (default runs/main)."""
import glob, collections, paths
print(collections.Counter(p[len(paths.RUNS) + 1:].split("/")[0] for p in glob.glob(f"{paths.RUNS}/*/s*/*.hdf5")))

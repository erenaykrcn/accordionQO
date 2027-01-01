# sourced by the run scripts; override any of these in the environment
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); REPO=$(dirname "$ROOT")
PERSIST_PY=${PERSIST_PY:-python}                   # needs torch, numpy, scipy, h5py, matplotlib, psutil, tqdm
PERSIST_RUNS=${PERSIST_RUNS:-$ROOT/runs/main}      # output: PERSIST_RUNS/COND/sSEED/*.hdf5
PERSIST_CACHE=${PERSIST_CACHE:-$ROOT/cache}        # thermal + VP_high states, about 10 MB per run, safe to delete
T_HOLD=${T_HOLD:-10e-3}; RATE=${RATE:-3.5}         # hold time (s), VP_hold_rate (1/s)

#!/bin/bash
# Full analysis of PERSIST_RUNS into PERSIST_RESULTS (default: results/, overwritten). Conditions run in parallel (13 processes).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$ROOT/scripts"; export PERSIST_RUNS PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; O=${PERSIST_RESULTS:-$ROOT/results}; mkdir -p "$O"; O=$(cd "$O" && pwd); export PERSIST_RESULTS=$O
for c in k150 k130 k160 k100 m100 m180; do
  $PERSIST_PY persist_kappa.py $c > "$O/persist_$c.txt" 2>&1 & $PERSIST_PY null_check.py $c > "$O/null_$c.txt" 2>&1 &
done
$PERSIST_PY persist_kappa.py long > "$O/persist_long.txt" 2>&1 & wait
$PERSIST_PY analyse.py > "$O/analyse.txt" 2>&1; $PERSIST_PY persist_plot.py > "$O/persist_plot.txt" 2>&1; $PERSIST_PY persist_light.py > "$O/persist_light.txt" 2>&1
grep -l Traceback "$O"/*.txt && exit 1; echo "analysis done: $O"

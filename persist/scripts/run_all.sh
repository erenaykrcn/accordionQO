#!/bin/bash
# The six conditions of the study.  usage: run_all.sh NPARALLEL FIRST_SEED LAST_SEED     (the study: 20 4001 4200)
# Finished runs are skipped, so it can be interrupted and restarted.
H=$(dirname "${BASH_SOURCE[0]}")
CONDS=("k150 150e3 50 8" "k130 130e3 50 8" "k160 160e3 50 8" "k100 100e3 50 8" "m100 100e3 40.38 6.460" "m180 180e3 57.62 9.220")
for s in $(seq $2 $3); do for c in "${CONDS[@]}"; do echo "$c $s"; done; done | xargs -P $1 -L1 bash "$H/run1.sh"

#!/bin/bash
# Submit one run7.sh job per seed with a single ssh login.
# usage: ./submit7_seeds.sh FIRST_SEED LAST_SEED script7-args...   (without --seed)
# DRY=1 ./submit7_seeds.sh ...   prints the remote command instead of running it.

set -e

if [ $# -lt 3 ]; then
    echo "usage: $0 FIRST_SEED LAST_SEED script7-args..." >&2
    exit 1
fi
FIRST=$1; LAST=$2; shift 2
ARGS="$*"

REMOTE="set -e
cd ~/accordionQO/torchgpe_v2/aging
for s in \$(seq $FIRST $LAST); do
    sbatch run7.sh $ARGS --seed \$s
done"

if [ "${DRY:-0}" = 1 ]; then
    echo "$REMOTE"
    exit 0
fi
ssh euler "bash -l -s" <<< "$REMOTE"

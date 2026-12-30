#!/bin/bash
# helper for xargs: "RVP=0.3 1001 12 0.5 0.6" -> env settings + runwave.sh
D="$(dirname "$0")"; envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
env "${envs[@]}" "$D/runwave.sh" "$@"

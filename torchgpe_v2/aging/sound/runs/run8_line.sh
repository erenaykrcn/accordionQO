#!/bin/bash
# helper for xargs: "VPL=12 DC=-0.07e6 1001 20 1.8" -> env settings + run8.sh
D="$(dirname "$0")"; envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
env "${envs[@]}" "$D/run8.sh" "$@"

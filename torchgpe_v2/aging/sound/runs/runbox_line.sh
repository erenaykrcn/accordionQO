#!/bin/bash
# helper for xargs: turns "VPH=20 1001 20 24 1.8 ..." / "VPL=4 ..." into an env setting + runbox.sh call
D="$(dirname "$0")"; envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
env "${envs[@]}" "$D/runbox.sh" "$@"

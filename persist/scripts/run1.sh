#!/bin/bash
# One simulation.  usage: run1.sh COND KAPPA_HZ VP_HIGH VP_LOW SEED      (skipped if its output exists)
# Only kappa (and, for the matched controls m*, the pump) differs from the original command.
# --save_every / --no_states change what is stored, not the dynamics. CPU: same light as the GPU to 2e-4 photons.
# m180: the pump is 1.1525x stronger, so the loss per scattered photon is set to 1/1.1525 to keep the atom loss equal.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; c=$1; o=$PERSIST_RUNS/$c/s$5
ls "$o"/*.hdf5 >/dev/null 2>&1 && exit 0
X=""; [ "$c" = m180 ] && X="--scatter_loss_fraction 0.8677"
mkdir -p "$o" "$PERSIST_CACHE" "$PERSIST_RUNS/log"; PERSIST_RUNS=$(cd "$PERSIST_RUNS" && pwd); PERSIST_CACHE=$(cd "$PERSIST_CACHE" && pwd)
cd "$REPO/torchgpe_v2/aging" || exit 1
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $PERSIST_PY script7.py \
 --N_particles 10000 --temperature 20 --box_length 8e-6 --grid_size 10e-6 --N_grid 100 \
 --VP_high $3 --T_ramp_up 5e-3 --t_high 1e-3 --T_ramp_down 1.8e-3 --VP_low $4 --VP_hold_rate $RATE \
 --t_hold $T_HOLD --gamma 0.1 --gamma_high 0 --gamma_hold 0 --cavity_detuning=-0.05e6 \
 --cavity_decay $2 --save_every 0.1 --no_states --seed $5 --cache_dir "$PERSIST_CACHE" \
 --output_dir "$PERSIST_RUNS/$c/s$5" $X > "$PERSIST_RUNS/log/${c}_s$5.log" 2>&1
e=$?; echo "$c s$5 exit $e"; exit $e

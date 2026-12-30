#!/bin/bash
# Readout diagnostic (where does the kick-readout signal deviate from |G|^2?): protocol B, 24 um, ONE kick 0.6 at
# tau = 2 ms, frames every 20 us through the 1 ms readout (so the kicked and unkicked parts can be separated in k-space).
#   usage: rundiag.sh SEED VP_HIGH READOUT_VP      (READOUT_VP 0.3 -> RUNS/wave/diag, 1.5 -> RUNS/wave/diag15)
#   Analysis: analysis/readout_diag.py (DIAG_DIR selects the folder).  ~1 GB per run.
#   save_every 0.02 changes the cache key, so the pre-quench state is recomputed (not bit-identical to the 0.1 ms twins;
#   the analysis uses the run's own frame at the kick time instead).
source "$(dirname "$0")/env.sh"; s=$1; V=$2; RVP=$3
case $RVP in 0.3) O=$RUNS/wave/diag;; *) O=$RUNS/wave/diag${RVP/./};; esac
mkdir -p $O/log; cd $AGING
OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $PY script7.py \
  --N_particles 90000 --temperature 20 --box_length 24e-6 --grid_size 28e-6 --N_grid 280 \
  --VP_high $V --T_ramp_up 5e-3 --t_high 1e-3 --T_ramp_down 1.8e-3 --VP_low 1.5 \
  --gamma 0.1 --gamma_high 0 --gamma_hold 0 --cavity_detuning=-0.05e6 --atomic_detuning 810e9 --save_every 0.02 --mask_fraction 0.85 \
  --t_hold 3.1e-3 --readout_start 2e-3 --readout_n 1 --readout_every 1.1e-3 --readout_time 1.0e-3 --readout_kick 0.6 --readout_VP $RVP \
  --seed $s --cache_dir $RUNS/boxscan/cache --output_dir $O/V${V}_s$s > $O/log/V${V}_s$s.log 2>&1
echo "diag V$V s$s rvp$RVP exit $?"

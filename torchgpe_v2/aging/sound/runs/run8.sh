#!/bin/bash
# 8 um box, 10k atoms (CPU, ~minutes per run).   usage: run8.sh SEED T RAMP_MS [states]
#   T in units of 5.58 nK (20 = 112 nK). Without "states": no frames stored (light + vortex counts every 0.1 ms).
#   Output: RUNS/tempscan/out/T{T}/s{seed} (ramp 1.8), out_r/R{ramp}/T{T}/s{seed} (other ramps), states/T{T}/s{seed} (frames every 0.1 ms)
source "$(dirname "$0")/env.sh"; s=$1; T=$2; Rm=$3; D=$RUNS/tempscan
if [ "$4" = states ]; then O=$D/states/T$T/s$s; X=""; elif [ "$Rm" = 1.8 ]; then O=$D/out/T$T/s$s; X=--no_states; else O=$D/out_r/R$Rm/T$T/s$s; X=--no_states; fi
mkdir -p $D/log; cd $AGING
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $PY script7.py \
  --N_particles 10000 --temperature $T --box_length 8e-6 --grid_size 10e-6 --N_grid 100 \
  --VP_high 50 --T_ramp_up 5e-3 --t_high 1e-3 --T_ramp_down ${Rm}e-3 --VP_low 8 --VP_hold_rate 3.8 --t_hold 25e-3 \
  --gamma 0.1 --gamma_high 0 --gamma_hold 0 --cavity_detuning=-0.05e6 --save_every 0.1 $X \
  --seed $s --cache_dir $D/cache --output_dir $O > $D/log/R${Rm}_T${T}_s${s}${4:+_$4}.log 2>&1
echo "8um T$T R$Rm s$s exit $?"

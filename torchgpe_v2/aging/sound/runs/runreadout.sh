#!/bin/bash
# Protocol B: quench to below threshold (VP_low 1.5), kick readout of g1 on the same gas (GPU).
#   usage: runreadout.sh SEED VP_HIGH KICK_RAD [BOX_UM=24] [EVERY_MS=4]    (used: kick 0.2 every 4 ms; kick 0 = matched control)
#   Output: RUNS/readout/out/L{L}_V{VPH}_k{KICK}_e{EVERY}/s{seed}
source "$(dirname "$0")/env.sh"; s=$1; V=$2; K=$3; L=${4:-24}; E=${5:-4}; D=$RUNS/readout
case $L in 8) G=10e-6; NG=100;; 16) G=20e-6; NG=200;; 24) G=28e-6; NG=280;; esac
F=$(python3 -c "print(($L/8)**2)"); N=$(python3 -c "print(int(10000*$F))"); DA=$(python3 -c "print(90e9*$F)")
mkdir -p $D/log; cd $AGING
OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $PY script7.py \
  --N_particles $N --temperature 20 --box_length ${L}e-6 --grid_size $G --N_grid $NG \
  --VP_high $V --T_ramp_up 5e-3 --t_high 1e-3 --T_ramp_down 1.8e-3 --VP_low 1.5 --t_hold 20e-3 \
  --gamma 0.1 --gamma_high 0 --gamma_hold 0 --cavity_detuning=-0.05e6 --atomic_detuning $DA --save_every 0.5 --mask_fraction 0.85 \
  --readout_every ${E}e-3 --readout_kick $K \
  --seed $s --cache_dir $RUNS/boxscan/cache --output_dir $D/out/L${L}_V${V}_k${K}_e$E/s$s > $D/log/L${L}_V${V}_k${K}_e${E}_s$s.log 2>&1
echo "readout L$L V$V k$K e$E s$s exit $?"

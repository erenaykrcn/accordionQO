#!/bin/bash
# Larger box, protocol A (hold above threshold) or the VP_low scan (GPU; CPU=1 for CPU).
#   usage: [VPH=..] [VPL=..] runbox.sh SEED T BOX_UM RAMP_MS [extra script7 args, e.g. --mask_fraction 0.85]
#   VPH = VP_high (default 50), VPL = VP_low (default 8). N = 10000*(L/8)^2 and atomic detuning = 90 GHz*(L/8)^2,
#   so N*eta^2 (distance from the self-organization threshold) matches the 8 um runs.
#   NSPREAD=x: atom number drawn per seed from a Gaussian of relative width x around 10000*(L/8)^2, atomic detuning kept
#   at the nominal value (as in a lab); tag _Ns{x}. Tests self-referencing against shot-to-shot atom-number scatter.
#   Output: RUNS/boxscan/out/L{L}/R{ramp}[_V{VPH}][_Vl{VPL}][_Ns{x}]/T{T}/s{seed}. Skips runs whose output exists.
source "$(dirname "$0")/env.sh"; s=$1; T=$2; L=$3; Rm=$4; shift 4; D=$RUNS/boxscan
case $L in 8) G=10e-6; NG=100;; 16) G=20e-6; NG=200;; 24) G=28e-6; NG=280;; 32) G=37e-6; NG=368;; *) echo "box $L not set up"; exit 1;; esac
F=$(python3 -c "print(($L/8)**2)"); N=$(python3 -c "print(int(10000*$F))"); DA=$(python3 -c "print(90e9*$F)")
[ -n "$NSPREAD" ] && N=$(python3 -c "import random; random.seed($s); print(int(round($N*(1+$NSPREAD*random.gauss(0,1)))))")
[ "${VPH:-50}" = 50 ] && unset VPH; [ "${VPL:-8}" = 8 ] && unset VPL
TAG=L$L/R$Rm${VPH:+_V$VPH}${VPL:+_Vl$VPL}${NSPREAD:+_Ns$NSPREAD}; O=$D/out/$TAG/T$T/s$s
ls $O/*.hdf5 >/dev/null 2>&1 && { echo "skip $O"; exit 0; }
OMP=2; if [ "$CPU" = 1 ]; then export CUDA_VISIBLE_DEVICES=""; OMP=1; fi
mkdir -p $D/log; cd $AGING
OMP_NUM_THREADS=$OMP MKL_NUM_THREADS=$OMP PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $PY script7.py \
  --N_particles $N --temperature $T --box_length ${L}e-6 --grid_size $G --N_grid $NG \
  --VP_high ${VPH:-50} --T_ramp_up 5e-3 --t_high 1e-3 --T_ramp_down ${Rm}e-3 --VP_low ${VPL:-8} --VP_hold_rate 3.8 --t_hold 25e-3 \
  --gamma 0.1 --gamma_high 0 --gamma_hold 0 --cavity_detuning=-0.05e6 --atomic_detuning $DA --save_every 0.1 \
  --seed $s --cache_dir $D/cache --output_dir $O "$@" > $D/log/${TAG//\//_}_T${T}_s$s.log 2>&1
echo "$TAG T$T s$s exit $?"

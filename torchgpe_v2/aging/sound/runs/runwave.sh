#!/bin/bash
# Wave-response measurement, protocol B (24 um box, quench to VP_low 1.5 below threshold, closed evolution after the quench).
#   usage: runwave.sh SEED VP_HIGH TAU_MS KICK [L=24]
#     TAU_MS = "truth": no readout, frames every 0.1 ms for 10 ms (the kick-free twin; ground truth at any kick time)
#     TAU_MS = number : ONE kick readout, KICK rad, TAU_MS after the ramp end; readout 1 ms long (light stored every 1 us,
#                       r = 8.3 um/ms * delay up to ~8 um); the run ends right after it. KICK 0 = matched control.
#   Same --save_every (0.1 ms) as the protocol-A box scan, so the cached pre-quench state is shared: kicked run and twin
#   follow the identical trajectory up to the kick (checked bit for bit).
#   NAT=n (env): atom number override (atomic detuning stays at the nominal value, as in a lab); folder L{L}_V{VPH}_N{n}.
#   RVP=x (env): pump during the readout (--readout_VP, default 1.5 E_r); tag _rvp{x}. Lower = less cavity feedback.
#   Output: RUNS/wave/L{L}_V{VPH}/truth/s{seed}  or  RUNS/wave/L{L}_V{VPH}/k{KICK}_t{TAU}[_rvp{RVP}]/s{seed}
source "$(dirname "$0")/env.sh"; s=$1; V=$2; TAU=$3; K=${4:-0.2}; L=${5:-24}; D=$RUNS/wave
case $L in 8) G=10e-6; NG=100;; 16) G=20e-6; NG=200;; 24) G=28e-6; NG=280;; esac
F=$(python3 -c "print(($L/8)**2)"); N=$(python3 -c "print(int(10000*$F))"); DA=$(python3 -c "print(90e9*$F)")
TAGN=""; [ -n "$NAT" ] && { N=$NAT; TAGN=_N$NAT; }
if [ "$TAU" = truth ]; then
  O=$D/L${L}_V$V$TAGN/truth/s$s; X="--t_hold 10e-3"
else
  O=$D/L${L}_V$V$TAGN/k${K}_t$TAU${RVP:+_rvp$RVP}/s$s
  X="--t_hold $(python3 -c "print(($TAU+1.1)*1e-3)") --readout_start ${TAU}e-3 --readout_n 1 --readout_every 1.1e-3 --readout_time 1.0e-3 --readout_kick $K --no_states${RVP:+ --readout_VP $RVP}"
fi
ls $O/*.hdf5 >/dev/null 2>&1 && { echo "skip $O"; exit 0; }
mkdir -p $D/log; cd $AGING
OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg $PY script7.py \
  --N_particles $N --temperature 20 --box_length ${L}e-6 --grid_size $G --N_grid $NG \
  --VP_high $V --T_ramp_up 5e-3 --t_high 1e-3 --T_ramp_down 1.8e-3 --VP_low 1.5 \
  --gamma 0.1 --gamma_high 0 --gamma_hold 0 --cavity_detuning=-0.05e6 --atomic_detuning $DA --save_every 0.1 --mask_fraction 0.85 \
  $X --seed $s --cache_dir $RUNS/boxscan/cache --output_dir $O > $D/log/L${L}_V${V}${TAGN}_${TAU}_k${K}${RVP:+_rvp$RVP}_s$s.log 2>&1
echo "wave L$L V$V tau$TAU k$K s$s exit $?"

#!/bin/bash
# Prints the job lines that produced the existing data set, one run per line.  usage: make_jobs.sh 8um|box|vplow|readout
#   8um     -> run8.sh        (CPU)   e.g.  ./make_jobs.sh 8um     | xargs -P 16 -L 1 ./run8.sh
#   box     -> runbox_line.sh (GPU)   e.g.  ./make_jobs.sh box     | xargs -P 4  -L 1 ./runbox_line.sh
#   vplow   -> runbox_line.sh (GPU)
#   readout -> runreadout.sh  (GPU)   e.g.  ./make_jobs.sh readout | xargs -P 4  -L 1 ./runreadout.sh
case $1 in
  8um)  for R in 0.6 1.8 5.4; do for T in 10 15 20 25; do for s in $(seq 1001 1150); do echo "$s $T $R"; done; done; done
        for s in $(seq 1001 1040); do echo "$s 20 1.8 states"; done ;;
  box)  for s in $(seq 1001 1040); do X=""; [ $s -gt 1015 ] && X=--no_states          # frames kept for 15 seeds only
          for V in 12 20 30 50; do echo "VPH=$V $s 20 24 1.8 --mask_fraction 0.85 $X"; done
          echo "VPH=50 $s 20 24 0.6 --mask_fraction 0.85 $X"; echo "VPH=50 $s 20 16 1.8 --mask_fraction 0.85 $X"; done ;;
  vplow) for s in $(seq 1001 1010); do for P in 4 6 12; do echo "VPL=$P $s 20 24 1.8 --mask_fraction 0.85 --save_every 0.25"; done; done ;;
  readout) for s in $(seq 1001 1020); do for V in 12 20 30 50; do echo "$s $V 0.2 24 4"; done; done
           # invasiveness pilot (seed 1001 only): kick 0.4 every 1 ms, and the kick-0 control
           for V in 12 20 50; do echo "1001 $V 0.4 24 1"; done; for V in 12 50; do echo "1001 $V 0 24 1"; done ;;
esac

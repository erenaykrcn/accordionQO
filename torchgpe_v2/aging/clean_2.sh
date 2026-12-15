#!/usr/bin/env bash
# Usage: ./cleanup.sh            (dry run: lists what would be deleted)
#        ./cleanup.sh --delete   (actually deletes)
set -euo pipefail
shopt -s nullglob

DIR="results"
P="Temp_Quench_LpL_pa90_ca0_pin-45_pout45_mo_T1_"

# Files to keep (glob patterns allowed)
KEEP=(
  "${P}30__T30_g0.1_N1150000_N2150000_tth0.005_L4e-05_J0_D-3e+06_VP93_a_s100N_grid512_id*.hdf5"
  "${P}30__T30_g0.05_N1150000_N2150000_tth0.005_L4e-05_J0_D-3e+06_VP93_a_s100N_grid512_id000.hdf5"
  "${P}150__T150_g0.1_N1150000_N2150000_tth0.005_L4e-05_J0_D-3e+06_VP93_a_s100N_grid512_id000.hdf5"
  "${P}30__T30_g0.05_N1150000_N2150000_tth0.0108_L4e-05_J0_D-3e+06_VP93_a_s100N_grid512_id000.hdf5"
  "${P}20__T20_g0.1_N140000_N240000_tth0.01_L4e-05_J0_D-2.5e+06_VP380_a_s100N_grid512_id000.hdf5"
)

DELETE=false
[[ "${1:-}" == "--delete" ]] && DELETE=true

count=0
for f in "$DIR"/"$P"*.hdf5; do
  name=$(basename "$f")
  keep=false
  for pat in "${KEEP[@]}"; do
    # unquoted $pat on the right side of == is treated as a glob pattern
    if [[ "$name" == $pat ]]; then keep=true; break; fi
  done
  if $keep; then
    echo "KEEP    $name"
  else
    count=$((count+1))
    if $DELETE; then
      rm -- "$f"
      echo "DELETED $name"
    else
      echo "WOULD DELETE $name"
    fi
  fi
done

$DELETE || echo -e "\nDry run: $count file(s) would be deleted. Re-run with --delete to remove them."

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset P1V1_OUT P1_V0_OUT
export NODE_OUT="${NODE_OUT:-$(mktemp -d)}"
mkdir -p "$NODE_OUT"
test -z "$(ls -A "$NODE_OUT")" || { echo 'Choose a new directory'; exit 1; }
echo "Replay in $NODE_OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$(mktemp -d)"
for stage in experiment credit analysis gradients; do
    "${PYTHON:-python3}" -m "jso_node.$stage"
done
for file in jso_node/records/*.csv; do cmp "$file" "$NODE_OUT/$(basename "$file")"; done
echo 'CSV comparison passed'
"${PLOT_PYTHON:-/usr/bin/python3}" -m jso_node.figure

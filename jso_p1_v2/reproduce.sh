#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset P1V1_OUT P1_V0_OUT NODE_OUT
export V2_OUT="${V2_OUT:-$(mktemp -d)}"
mkdir -p "$V2_OUT"
test -z "$(ls -A "$V2_OUT")" || { echo 'Use an empty output directory'; exit 1; }
echo "Results in $V2_OUT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -m jso_p1_v2.common
"$PYTHON" -m unittest -v jso_p1_v2.test_v2 jso_p1_v1.test_v1 jso_p1_v0.test_adapter tests.test_sim jso.tests.test_ppo 2>&1 | tee "$V2_OUT/checks.log"
for stage in train validate evaluate analysis attribution verify; do
    "$PYTHON" -m "jso_p1_v2.$stage" 2>&1 | tee "$V2_OUT/$stage.log"
done
for file in inputs.csv {C,A,B}_train.csv {A,B}_branches.csv validation.csv curves.csv audit_branches.csv behavior.csv sampling.csv contrasts.csv choices.csv; do
    cmp "jso_p1_v2/records/$file" "$V2_OUT/$file"
done
"${PLOT_PYTHON:-/usr/bin/python3}" -m jso_p1_v2.figure

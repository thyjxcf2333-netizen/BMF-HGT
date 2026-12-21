#!/usr/bin/env bash
# Recompute the registered run into an independent, empty directory.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PYTHON:?Set PYTHON to the CPU PyTorch interpreter}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export APPROX_OUT="${APPROX_OUT:-$(mktemp -d)}"
mkdir -p "$APPROX_OUT"
test -z "$(ls -A "$APPROX_OUT")" || { echo 'Use a fresh directory'; exit 1; }
export MPLCONFIGDIR="$(mktemp -d)"
echo "Results $APPROX_OUT"
"$PYTHON" -m jso_approx.data
"$PYTHON" -m unittest jso.tests.test_env jso.tests.test_ppo -v > "$APPROX_OUT/original_tests.log" 2>&1
"$PYTHON" -m jso_approx.baseline
run_training_seed() {
    "$PYTHON" -m jso_approx.experiment "$1" 2>&1 | tee "$APPROX_OUT/training_$1.log"
}
run_training_seed 44401
if grep -q '"accepted": true' "$APPROX_OUT/gate.json"; then
    run_training_seed 44402
    run_training_seed 44403
fi
"$PYTHON" -m jso_approx.evaluate 2>&1 | tee "$APPROX_OUT/evaluation.log"
/usr/bin/python3 -m jso_approx.analysis
"$PYTHON" -m jso_approx.verify | tee "$APPROX_OUT/verification.log"
if grep -q '"accepted": true' "$APPROX_OUT/gate.json"; then
    /usr/bin/python3 -m jso_approx.plot
fi

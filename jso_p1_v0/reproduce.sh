#!/usr/bin/env bash
# Reproduce only the registered, completed 44401 diagnostic, never auto-expand.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PYTHON:?Set PYTHON to the CPU PyTorch interpreter}"
export P1_V0_OUT="${P1_V0_OUT:-$(mktemp -d)}"
mkdir -p "$P1_V0_OUT"
test -z "$(ls -A "$P1_V0_OUT")" || { echo 'Choose an empty directory'; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
echo "Output $P1_V0_OUT"
"$PYTHON" -m jso_p1_v0.common
"$PYTHON" -m unittest -v jso_p1_v0.test_adapter tests.test_sim jso.tests.test_ppo 2>&1 | tee "$P1_V0_OUT/checks.log"
"$PYTHON" -m jso_p1_v0.train 44401 2>&1 | tee "$P1_V0_OUT/training_44401.log"
"$PYTHON" -m jso_p1_v0.evaluate 2>&1 | tee "$P1_V0_OUT/eval.log"
"$PYTHON" -m jso_p1_v0.analysis
"$PYTHON" -m jso_p1_v0.rotation
/usr/bin/python3 -m jso_p1_v0.figure

#!/usr/bin/env bash
# Replay the registered single-seed diagnostic in an empty output directory.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PYTHON:?Set PYTHON to the PyTorch CPU interpreter}"
unset P1_V0_OUT
export P1V1_OUT="${P1V1_OUT:-$(mktemp -d)}"
mkdir -p "$P1V1_OUT"
test -z "$(ls -A "$P1V1_OUT")" || { echo 'Choose an empty directory'; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
echo "Output $P1V1_OUT"
sha256sum --quiet -c jso_p1_v0/SHA256SUMS
"$PYTHON" -m jso_p1_v1.core
"$PYTHON" -m unittest -v jso_p1_v1.test_v1 jso_p1_v0.test_adapter tests.test_sim jso.tests.test_ppo 2>&1 | tee "$P1V1_OUT/checks.log"
"$PYTHON" -m jso_p1_v1.train 44401 2>&1 | tee "$P1V1_OUT/train_44401.log"
"$PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["accepted"] is False, "Gate differs from archived run. Stop for review."' "$P1V1_OUT/gate.json"
"$PYTHON" -m jso_p1_v1.evaluate 2>&1 | tee "$P1V1_OUT/test.log"
"$PYTHON" -m jso_p1_v1.analysis
"$PYTHON" -m jso_p1_v1.margins
"${PLOT_PYTHON:-/usr/bin/python3}" -m jso_p1_v1.figure
for item in inputs.csv curves.csv paired.csv probes.csv contrasts.csv fixed_controls.csv margins.csv train_curve.csv; do
    cmp "jso_p1_v1/records/$item" "$P1V1_OUT/$item"
done

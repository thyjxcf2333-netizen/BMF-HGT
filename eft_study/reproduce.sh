#!/usr/bin/env bash
# Replay only the registered 16-order study. Requires a Git checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
export EFT_OUT="${EFT_OUT:-$(mktemp -d)}"
mkdir -p "$EFT_OUT"
test -z "$(ls -A "$EFT_OUT")" || { echo 'Choose an empty directory'; exit 1; }
echo "Output $EFT_OUT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
PYTHON="${PYTHON:-/usr/bin/python3}"
"$PYTHON" -m eft_study.labels dev
"$PYTHON" -m eft_study.develop
for f in dev_labels dev_D dev_rates; do cmp "eft_study/records/$f.csv" "$EFT_OUT/$f.csv"; done
"$PYTHON" -m unittest -v eft_study.test_eft tests.test_sim 2>&1 | tee "$EFT_OUT/checks.log"
"$PYTHON" -m eft_study.labels test
"$PYTHON" -m eft_study.closed | tee "$EFT_OUT/closed.log"
"$PYTHON" -m eft_study.analysis
"$PYTHON" -m eft_study.audit | tee "$EFT_OUT/audit.log"
"$PYTHON" -m eft_study.examples
"$PYTHON" -m eft_study.figure
for f in test_labels test_branches test_history planner_states examples; do cmp "eft_study/records/$f.csv" "$EFT_OUT/$f.csv"; done

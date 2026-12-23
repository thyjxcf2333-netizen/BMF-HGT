#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export INFO_OUT="${INFO_OUT:-$(mktemp -d)}"
mkdir -p "$INFO_OUT"
test -z "$(ls -A "$INFO_OUT")"
echo "$INFO_OUT"
export MPLCONFIGDIR="$(mktemp -d)"
p=${PYTHON:-/usr/bin/python3}
"$p" -m unittest decision_info.test_info tests.test_sim
"$p" -m decision_info.study train
cmp decision_info/records/weights.json "$INFO_OUT/weights.json"
"$p" -m decision_info.study offline
"$p" -m decision_info.study closed
"$p" -m decision_info.analysis
"$p" -m decision_info.study joint
"$p" -m decision_info.review
"$p" -m decision_info.check_results
"$p" -m decision_info.figure
for f in inputs curve recommendations offline_counts offline_summary paired opportunities changes cases space; do
    cmp "decision_info/records/$f.csv" "$INFO_OUT/$f.csv"
done
"$p" - <<'PY'
import os
from decision_info import study
for f in ('train','offline','joint','closed','actions'):
    def rows(folder):
        study.OUT=folder
        return [{k:v for k,v in row.items() if k not in ('ms','ns')} for row in study.read(f)]
    assert rows(study.ROOT/'records')==rows(study.Path(os.environ['INFO_OUT'])),f
print('Deterministic data, parameters and tests match the archive.')
PY

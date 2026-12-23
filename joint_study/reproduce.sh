#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=${PYTHON:-/usr/bin/python3}
if [[ "${1:-verify}" == verify ]]; then
    unset JOINT_OUT
    sha256sum --quiet -c joint_study/SHA256SUMS
    "$p" -m joint_study.verify_records
    exit
fi
[[ "$1" == replay ]]
export JOINT_OUT="${JOINT_OUT:-$(mktemp -d)}"
mkdir -p "$JOINT_OUT"
test -z "$(ls -A "$JOINT_OUT")"
echo "$JOINT_OUT"
export MPLCONFIGDIR="$(mktemp -d)"
"$p" -m unittest -v tests.test_sim
"$p" -m joint_study.preflight
for split in history dev freeze; do "$p" -m joint_study.run "$split"; done
"$p" -m joint_study.traces before
"$p" -m joint_study.stats seal
for split in test closed; do "$p" -m joint_study.run "$split"; done
"$p" -m joint_study.traces after
"$p" -m joint_study.stats score
"$p" -m joint_study.verify_records
"$p" -m joint_study.figure
for file in inputs historical transmission matches intervals detection episodes alerts; do
    cmp "joint_study/records/$file.csv" "$JOINT_OUT/$file.csv"
done

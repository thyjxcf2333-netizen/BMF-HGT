#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=${PYTHON:-/usr/bin/python3}
if [[ "${1:-verify}" == verify ]]; then
    unset SJ_OUT
    sha256sum --quiet -c selective_joint_study/records/SHA256SUMS
    "$p" -m selective_joint_study.review verify
    exit
fi
[[ "$1" == replay ]]
export SJ_OUT="${SJ_OUT:-$(mktemp -d)}"
mkdir -p "$SJ_OUT"
test -z "$(ls -A "$SJ_OUT")"
echo "$SJ_OUT"
"$p" -m selective_joint_study.history
"$p" -m unittest -v tests.test_sim selective_joint_study.test_policy
"$p" -m selective_joint_study.run pilot
"$p" -m selective_joint_study.review pilot
"$p" -m selective_joint_study.analysis seal
"$p" -m selective_joint_study.run test
"$p" -m selective_joint_study.review export
"$p" -m selective_joint_study.analysis score
"$p" -m selective_joint_study.review verify
for f in inputs old_alerts old_groups test_states alerts examples groups intervals strata balance; do
    cmp "selective_joint_study/records/$f.csv" "$SJ_OUT/$f.csv"
done

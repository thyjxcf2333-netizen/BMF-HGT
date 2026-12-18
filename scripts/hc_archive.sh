#!/usr/bin/env bash
# From the repository root. Preserve raw actions, flows, complete inputs by seed and metadata.
set -euo pipefail
[[ "$1" == fixed || "$1" == expanded ]]
python3 -B -m src.concurrency.check "$1"
out=reports/concurrency
cp runs/hc01/"$1"{,_extra}.csv "$out/"
tar -czf "$out/$1.tar.gz" -C runs/hc01 "$1"{,_extra}{,.log,_meta.json,.csv}
tar -dzf "$out/$1.tar.gz" -C runs/hc01

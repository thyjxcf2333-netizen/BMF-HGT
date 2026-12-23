#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
export ARRIVAL_OUT="${ARRIVAL_OUT:-$(mktemp -d)}"
mkdir -p "$ARRIVAL_OUT"
test -z "$(ls -A "$ARRIVAL_OUT")"
echo "Output $ARRIVAL_OUT"
p=${PYTHON:-/usr/bin/python3}
"$p" -m arrival_cf.common
"$p" -m unittest -v arrival_cf.test_cf tests.test_sim
"$p" -m arrival_cf.experiment freeze
"$p" -m arrival_cf.freeze
for f in inputs.csv development.csv development.json freeze_candidates.csv freeze_grid.csv; do
    cmp "arrival_cf/records/$f" "$ARRIVAL_OUT/$f"
done
"$p" -m arrival_cf.experiment test
"$p" -m arrival_cf.analysis
"$p" -m arrival_cf.audit
"$p" -m arrival_cf.diagnose
"$p" -m arrival_cf.effects
"$p" -m arrival_cf.figure
for f in test_candidates.csv counts.csv metrics.csv paired.csv recommendations.csv diagnostic.csv examples.csv effects.csv effects_groups.csv; do
    cmp "arrival_cf/records/$f" "$ARRIVAL_OUT/$f"
done
"$p" - <<'PY'
import csv
from arrival_cf.common import ROOT,OUT,meta
import json
def stable(path):
    with path.open() as f:
        return [{k:v for k,v in row.items() if not k.endswith('_ns')} for row in csv.DictReader(f)]
for phase in ('freeze','test'):
    for name in ('effort','path'):
        f=f'{phase}_{name}.csv'
        assert stable(OUT/f)==stable(ROOT/'records'/f),f
for key in ('checks','passed','step_shortfall'):
    assert meta('gate')[key]==json.loads((ROOT/'records/gate.json').read_text())[key]
print("Replay matches all candidates, paths, counts, recommendations and gates.")
PY

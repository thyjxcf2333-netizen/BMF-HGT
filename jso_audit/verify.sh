#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PYTHON:?Set PYTHON to the CPU PyTorch interpreter used in the pilot}"
export JSO_AUDIT_OUT="$(mktemp -d)"
export PYTHONDONTWRITEBYTECODE=1
unset JSO_OUTPUT
/usr/bin/python3 -V
"$PYTHON" -c "import sys,torch; print(sys.version.split()[0],torch.__version__)"
/usr/bin/python3 -m jso_audit.reference
/usr/bin/python3 -m jso_audit.units
/usr/bin/python3 -m jso_audit.crosscheck
/usr/bin/python3 -m jso_audit.figures
"$PYTHON" -m jso_audit.replay
/usr/bin/python3 -m jso_audit.bounds
/usr/bin/python3 -m jso_audit.chart
/usr/bin/python3 -m unittest -v jso_audit.test_audit
diff -qr jso_audit/results "$JSO_AUDIT_OUT"
echo 'Fresh CSV and PNG identical'
sha256sum --quiet -c jso/SHA256SUMS
git diff --exit-code d74901c -- src tests configs reports jso
echo 'Pilot checksums match and P1/JSO diff clean'

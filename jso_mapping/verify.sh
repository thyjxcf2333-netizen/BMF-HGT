#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$work/mpl" MAPPING_OUT="$work/results"
unset JSO_AUDIT_OUT
/usr/bin/python3 -c 'import sys,PIL,numpy,matplotlib; print(sys.version.split()[0],PIL.__version__,numpy.__version__,matplotlib.__version__)'
/usr/bin/pdftoppm -v
sha256sum --quiet -c jso/SHA256SUMS
sha256sum --quiet -c jso_audit/SHA256SUMS
for m in points mapping remote checks plot; do
    /usr/bin/python3 -m "jso_mapping.$m"
done
/usr/bin/python3 -m unittest -v jso_mapping.test_checks jso_audit.test_audit
diff -qr jso_mapping/results "$MAPPING_OUT"
echo "Identical data and chart"
git diff --exit-code d31635f -- src configs tests reports jso jso_audit
sha256sum --quiet -c jso/SHA256SUMS
sha256sum --quiet -c jso_audit/SHA256SUMS
echo "Pilot, parameter audit and P1 unchanged"

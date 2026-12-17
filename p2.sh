#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ -n "${BMF_PYTHON:-}" ]]; then
    PYTHON="$BMF_PYTHON"
elif python3 -c 'import torch, numpy' 2>/dev/null; then
    PYTHON=python3
elif [[ -f runs/legacy_20261217_01/env.sh ]]; then
    source runs/legacy_20261217_01/env.sh
else
    echo 'Set BMF_PYTHON to a Python interpreter with PyTorch and NumPy.' >&2
    exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PYTHON" -B -c 'import torch, numpy; print("PyTorch",torch.__version__,"CUDA",torch.cuda.is_available())'
if [[ "${1:-}" = test ]]; then
    exec "$PYTHON" -B -m unittest discover -v
fi
exec "$PYTHON" -B -m src.p2 "$@"

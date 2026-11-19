#!/usr/bin/env bash
set -euo pipefail
LPI_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONNOUSERSITE=1
cd "$LPI_ROOT"
if [[ -n "${DIFFUSIONDET_PYTHON:-}" ]]; then
    exec "$DIFFUSIONDET_PYTHON" tools/lpi_evaluate.py "$@"
fi
exec conda run --no-capture-output -n Difdet python tools/lpi_evaluate.py "$@"

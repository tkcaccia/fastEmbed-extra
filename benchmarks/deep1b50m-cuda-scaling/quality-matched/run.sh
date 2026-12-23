#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then echo 'usage: bash run.sh INPUT_FBIN N NEW_WORKDIR' >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
work=$3
mkdir "$work"
mkdir "$work/receipts" "$work/scratch"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python_stage() { "${QUALITY_PYTHON:-python3}" -Bs "$here/quality.py" "$1" "$2" "$3" "$4"; }
python_stage start "$@"
if [[ ${HOST_TEST_ONLY:-0} == 1 ]]; then
    "${RSCRIPT:-Rscript}" --vanilla "$here/native.R" host "$@"
    python_stage host "$@"
else
    "${RSCRIPT:-Rscript}" --vanilla "$here/native.R" native "$@"
    "${RAPIDS_PYTHON:-${QUALITY_PYTHON:-python3}}" -Bs "$here/quality.py" cuml "$@"
    "${RSCRIPT:-Rscript}" --vanilla "$here/native.R" replay "$@"
    python_stage score "$@"
fi
(cd "$work/receipts" && sha256sum ./*.json > SHA256SUMS)

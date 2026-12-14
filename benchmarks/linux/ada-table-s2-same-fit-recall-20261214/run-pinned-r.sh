#!/usr/bin/env bash
set -Eeuo pipefail
benchmark=$(dirname -- "$0")
source "$benchmark/runtime-env.sh"
export R_LIBS=/opt/fer-ada-latest/library R_LIBS_USER=/opt/fer-ada-latest/library
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
cmp -- "$benchmark/source-lock.tsv" /opt/fer-ada-latest/source-lock.tsv
exec /opt/r46/bin/Rscript --vanilla "$@"

#!/usr/bin/env bash
# CPU-only component checks for Supplementary Table S8.
set -euo pipefail
if [[ $# != 1 || ! -f "$1/src/resident_tsne_attraction.h" ]]; then
  echo 'Usage: bash run.sh /path/to/fastEmbedR-source' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
source_tree=$(cd "$1" && pwd -P)
if [[ "$(uname -s)" != Linux || "$(getconf LONG_BIT)" != 64 ]]; then
  echo 'The sparse mapping fixtures require 64-bit Linux.' >&2
  exit 2
fi
umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/fastEmbedR-s8.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TMP="$scratch" TEMP="$scratch"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export R_USER_CACHE_DIR="$scratch" R_USER_DATA_DIR="$scratch"
export TZ=UTC
ulimit -c 0
(cd "$source_tree/src" && sha256sum --check --strict "$here/source.sha256")
# Check the filesystem before opening any multi-terabyte logical files.
truncate --size=1G "$scratch/hole"
if [[ $(stat --format=%b "$scratch/hole") -gt 128 ]]; then
  echo 'Use TMPDIR on a local filesystem supporting sparse files.' >&2
  exit 2
fi
Rscript --vanilla "$here/check_files.R"
"${CXX:-c++}" -std=c++17 -O2 -I"$source_tree/src" "$here/check_tsne.cpp" -o "$scratch/tsne"
"$scratch/tsne"
python3 -IB "$here/check_umap.py" "$source_tree"

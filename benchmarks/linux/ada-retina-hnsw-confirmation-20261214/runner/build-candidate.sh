#!/usr/bin/env bash
set -Eeuo pipefail
[[ $# == 4 ]]
benchmark=$1; source=$2; scratch=$3; out=$4
source "$benchmark/runtime-env.sh"
stock=/opt/fer-ada-latest/library
cmp "$benchmark/source-lock.tsv" /opt/fer-ada-latest/source-lock.tsv
export OMP_NUM_THREADS=4 MAKEFLAGS=-j4
export R_LIBS="$stock" R_LIBS_USER="$stock" TMPDIR="$scratch/install-tmp"
unset FAISSR_FAISS_QUERY_BATCH_SIZE
mkdir "$scratch"/{source,library,install-tmp}
tar -xzf "$source/faissR.tar.gz" -C "$scratch/source"
timeout -s TERM -k 20s 8m /usr/bin/time -v -o "$out/candidate-build.time" \
    /opt/r46/bin/R CMD INSTALL --preclean --no-multiarch --library="$scratch/library" "$scratch/source/faissR" \
    > "$out/candidate-install.log" 2>&1
grep -Fq 'Building bundled CPU-only FAISS 1.11.0' "$out/candidate-install.log"
ldd "$scratch/library/faissR/libs/faissR.so" > "$out/candidate-link.log"
if grep -Eq 'not found|libfaiss([_.-]|\.so)|libmkl[^[:space:]]*\.so' "$out/candidate-link.log"; then exit 1; fi

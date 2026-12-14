#!/usr/bin/env bash
set -euo pipefail
bundle=$1
arm=$2
runtime=$3
out=$4
deadline=$5
image=$6
shift 6
cd "$bundle"
sha256sum -c SHA256SUMS
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export BENCHMARK_IMAGE="$image"
export NVIDIA_PYTHON=/opt/conda/bin/python
if [[ $arm = native ]]; then
    test "$(cat "$runtime/exit-code")" = 0
    cmp source-lock.tsv "$runtime/source-lock.tsv"
    cmp input-receipt.json "$runtime/input.json"
    mkdir /tmp/fastembedr-scaling-runtime
    stage=/tmp/fastembedr-scaling-runtime
    cp "$runtime/runtime.tar" "$stage/runtime.tar"
    (cd "$stage" && sha256sum -c "$runtime/runtime.sha256")
    tar -xf "$stage/runtime.tar" -C "$stage"
    rm "$stage/runtime.tar"
    prefix="$stage/r"
    (cd "$prefix" && sha256sum -c library.sha256 && cmp source-lock.tsv "$bundle/source-lock.tsv")
    test ! -e "$prefix/source-overlays.sha256"
    export NATIVE_RUNTIME_RECEIPT="$runtime/runtime.sha256"
    export PATH="$prefix/bin:$PATH"
    export LD_LIBRARY_PATH="$prefix/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}"
    export R_LIBS="$prefix/lib/R/library" R_LIBS_USER="$prefix/lib/R/library"
    export R_ENVIRON_USER=/dev/null R_PROFILE_USER=/dev/null
fi
mkdir /tmp/deep1b-umap-pair
exec /opt/conda/bin/python "$bundle/pair.py" --input-receipt "$bundle/input-receipt.json" \
    --arm "$arm" --work /tmp/deep1b-umap-pair --output "$out" \
    --deadline-seconds "$deadline" "$@"

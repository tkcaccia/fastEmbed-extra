#!/usr/bin/env bash
set -euo pipefail
# Build this host-only probe directly from the candidate's sampling rules.
dir=$(cd "$(dirname "$0")" && pwd)
kernels="$1/src/embedding_cuda_kernels.cpp"
out=$2
test -r "$kernels" && test ! -e "$out"
mkdir -p "$out"
sed -n -e '/^static __device__ __forceinline__ unsigned int mix_uint(/,/^}/p' \
       -e '/^static __device__ __forceinline__ unsigned int deterministic_vertex(/,/^}/p' \
       -e '/^positive_samples_this_epoch_umap_schedule(/,/^}/p' \
       -e '/^negative_samples_this_epoch_umap_schedule(/,/^}/p' "$kernels" |
    sed -e 's/__device__ __forceinline__/inline/' \
        -e 's/^positive_samples_this_epoch_/static inline int &/' \
        -e 's/^negative_samples_this_epoch_/static inline int &/' > "$out/rules.h"
sha256sum "$kernels" "$out/rules.h" "$dir/locality.cpp" | sed 's@  .*/@  @' > "$out/source.sha256"
g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -ffp-contract=off -I"$out" "$dir/locality.cpp" -o "$out/locality"

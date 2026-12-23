#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo 'usage: bash build.sh FASTEMBEDR_CHECKOUT NEW_OUTPUT_DIR' >&2
  exit 2
fi
src=$(realpath "$1")/src/embedding_cuda_kernels.cpp
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$2"
out=$(realpath "$2")
sed -n '/^__global__ void opentsne_sparse_attractive_kernel(/,/^}/p' "$src" \
  > "$out/production-attraction.cuh"
grep -q 'probabilities ? probabilities\[gid\] : uniform' \
  "$out/production-attraction.cuh"
nvcc=${NVCC:-nvcc}
arch=${CUDA_ARCH:-120}
"$nvcc" --version > "$out/nvcc-version.txt"
"$nvcc" -ccbin="${CUDAHOSTCXX:-/usr/bin/g++}" -O3 -std=c++17 \
  "-arch=sm_$arch" -I"$out" "$here/force.cu" -o "$out/tsne-register"
sha256sum "$src" "$out/production-attraction.cuh" "$here/force.cu" \
  "$here/build.sh" "$here/make-start.R" "$out/tsne-register" > "$out/SHA256SUMS"

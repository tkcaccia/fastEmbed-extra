#!/usr/bin/env bash
# Accept either the source-tree layout or the flat, checksum-locked CPU bundle.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1")
lib=$(realpath "$2")
dst=$(realpath -m "$3")
host=${CUDAHOSTCXX:-/usr/bin/g++}
blocks=$here/../../compute-qualification/blocks
if [[ -s $here/pair-kernel.cuh ]]; then blocks=$here; fi
test -s "$src/Makevars" && test -s "$lib" && test -x "$host"
for f in "$dst" "$dst.o" "$dst.source.sha256"; do test ! -e "$f" || exit 2; done
grep -q -- '-DFASTEMBEDR_HAS_NCCL' "$src/Makevars"
rflags=-L/usr/lib/R/lib
if [[ $# -eq 4 ]]; then
    prefix=$(realpath "$4")
    rflags="-L$prefix/lib -L/opt/conda/lib -L$prefix/lib/R/lib"
fi
cd "$src"
make -f - local-probe <<MAKE
include Makevars
.PHONY: local-probe
local-probe:
	\$(NVCC) \$(CUDA_NVCCFLAGS) -I. -c "$here/local-step.cu" -o "$dst.o"
	"$host" -o "$dst" "$dst.o" "$lib" $rflags \$(PKG_LIBS) -lR
MAKE
ldd -r "$dst" > "$dst.ldd"
grep -q 'libnccl.so.2 =>' "$dst.ldd"
if grep -E 'not found|undefined symbol|libfaiss[._-]' "$dst.ldd"; then exit 1; fi
sha256sum "$lib" "$dst" "$here"/local-{step.cu,plan.hpp} \
    "$blocks"/{pair-directory.hpp,pair-kernel.cuh,split.cu} \
    Makevars embedding_cuda_kernels.cpp embedding_cuda_bridge.cpp \
    umap_optimizer_common.h fast_knn_umap.cpp \
    | awk '{n=split($2,x,"/"); print $1"  "x[n]}' > "$dst.source.sha256"

#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1"); lib=$(realpath "$2"); dst=$(realpath -m "$3")
probe=${4:-split.cu}
case "$probe" in split.cu|pair-step.cu|../tsne-tuning/force.cu) ;; *) exit 1;; esac
test ! -e "$dst"
cd "$src"
make -f - probe <<MAKE
include Makevars
.PHONY: probe
probe:
	\$(NVCC) \$(CUDA_NVCCFLAGS) -I. -c "$here/$probe" -o "$dst.o"
	/usr/bin/g++ -o "$dst" "$dst.o" "$lib" \$(PKG_LIBS) -L/usr/lib/R/lib -lR
MAKE

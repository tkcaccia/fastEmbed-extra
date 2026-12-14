#!/usr/bin/env bash
set -euo pipefail
bundle=$1
build_id=$2
arch=120
work=/tmp/fastembedr-scaling-runtime
out=$work/publication-overlay
prefix=$work/r
base=/results/deep1b50m-cuda-scaling/build-h200-ce5d08c24ba4
publication=/runner/figure4-resident-paired-20261211/$build_id
[[ "$build_id" =~ ^blackwell-overlay-[0-9a-f]{12}$ ]]
test ! -e "$work"
mkdir -p "$out" "$work/source"
trap 'code=$?; date -u +%FT%TZ; printf "local_exit=%s\n" "$code"; exit "$code"' EXIT
cd "$bundle"
sha256sum -c SHA256SUMS
python -B overlay.py preflight "$publication"
python -B overlay.py check-base "$base"
python -B base/materialize.py "$base" "$work/base" 90
tar -xf "$work/base/runtime.tar" -C "$work" r
(cd "$prefix" && sha256sum -c library.sha256)
cmp source-lock.tsv "$prefix/source-lock.tsv"
cp source-lock.tsv "$out/"
for pkg in gpuinfo faissR fastEmbedR; do
    tar -xzf "$pkg-source.tar.gz" -C "$work/source"
    test -s "$work/source/$pkg/DESCRIPTION" || {
        echo "Source archive must contain $pkg/DESCRIPTION" >&2
        exit 1
    }
done
export CUDA_VISIBLE_DEVICES="" CONDA_OVERRIDE_CUDA=12.9 MAKEFLAGS=-j2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mamba create -y -p "$work/tools" --file "$bundle/locks/compiler-lock.txt" \
    > "$out/compiler.log" 2>&1 || {
    tail -n 70 "$out/compiler.log"
    exit 1
}
mamba list -p "$prefix" --explicit > "$out/conda-lock.txt"
mamba list -p "$work/tools" --explicit > "$out/compiler-lock.txt"
export PATH="$work/tools/bin:$prefix/bin:$PATH"
export LD_LIBRARY_PATH="$prefix/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}"
export JAVA_HOME=""
export CUDA_HOME=/opt/conda CUVS_HOME=/opt/conda NCCL_HOME=/opt/conda
export FAISS_HOME="$prefix"
export CUDAHOSTCXX="$work/tools/bin/x86_64-conda-linux-gnu-g++"
export FAISSR_CUDA_FLAGS="-ccbin=$CUDAHOSTCXX"
{
    "$CUDA_HOME/bin/nvcc" --version
    "$CUDAHOSTCXX" --version
} | tee "$out/toolchain.txt"
test -x "$CUDA_HOME/bin/nvcc"
mamba list -p "$CUDA_HOME" --explicit > "$out/rapids-lock.txt"
grep 'libcuvs-26.06' "$out/rapids-lock.txt"
test -f "$CUVS_HOME/include/cuvs/neighbors/cagra.h"
if grep -qE 'cuvsDataset_t dataset' "$CUVS_HOME/include/cuvs/neighbors/cagra.h"; then
    echo "Unexpected cuVS dataset ABI for current faissR"
    exit 1
fi
mamba install -y -p "$CUDA_HOME" --no-deps --override-channels \
    -c conda-forge 'libcufft-dev=11.4.1.4' > "$out/cufft-install.log" 2>&1 || {
    tail -n 70 "$out/cufft-install.log"
    exit 1
}
find "$CUDA_HOME/lib" "$CUDA_HOME/targets" -name 'libcufft.so' -print |
    tee "$out/cufft-dev-paths.txt"
test -s "$out/cufft-dev-paths.txt"
test -f "$NCCL_HOME/include/nccl.h"
mamba list -p "$CUDA_HOME" --explicit > "$out/rapids-lock.txt"
for lock in conda-lock.txt compiler-lock.txt rapids-lock.txt; do
    diff -u <(grep '^https://' "$bundle/locks/$lock" | LC_ALL=C sort) \
        <(grep '^https://' "$out/$lock" | LC_ALL=C sort)
done
export R_LIBS="$prefix/lib/R/library" R_LIBS_USER="$prefix/lib/R/library"
export R_ENVIRON_USER=/dev/null R_PROFILE_USER=/dev/null
export FAISSR_USE_CUDA=1 FAISSR_REQUIRE_CUDA=1 FAISSR_USE_CUVS=1
export FAISSR_REQUIRE_CUVS=1 FAISSR_SKIP_CUDA_RUNTIME_CHECK=1
export FAISSR_CUDA_ARCH="$arch"
export FAISSR_REQUIRE_FAISS=1 FAISSR_USE_CUVS_COMPACT=1
"$CUDA_HOME/bin/nvcc" --list-gpu-arch | grep -Fxq compute_120
export FASTEMBEDR_USE_CUDA=1 FASTEMBEDR_REQUIRE_CUDA=1
export FASTEMBEDR_USE_NCCL=1
export FASTEMBEDR_CUDA_ARCH="$arch"
for pkg in gpuinfo faissR fastEmbedR; do
    R CMD INSTALL --preclean -l "$R_LIBS" "$work/source/$pkg"         > "$out/$pkg-install.log" 2>&1 || {
        tail -n 90 "$out/$pkg-install.log"
        if test -f "$work/source/$pkg/config.log"; then
            cp "$work/source/$pkg/config.log" "$out/$pkg-config.log"
            tail -n 90 "$out/$pkg-config.log"
        fi
        exit 1
    }
done
Rscript --vanilla -e 'library(fastEmbedR); library(float);
    stopifnot(fastEmbedR:::massive_nccl_available_cpp());
    print(sessionInfo())' > "$out/sessionInfo.txt"
Rscript --vanilla -e 'library(fastEmbedR);
    stopifnot(faissR:::file_cagra_compact_supported_cpp(),
        exists("repair_embedding_neighbors", asNamespace("fastEmbedR"),
            inherits = FALSE))'
for pkg in faissR fastEmbedR; do
    grep -m 1 -F -- 'code=sm_120' "$out/$pkg-install.log" > "$out/$pkg-arch.txt"
    test -s "$out/$pkg-arch.txt"
    printf '%s package nvcc emitted sm_120\n' "$pkg" | tee -a "$out/toolchain.txt"
done
(cd "$prefix" && sha256sum lib/R/library/{gpuinfo,faissR,fastEmbedR}/libs/*.so)     > "$out/library.sha256"
python -B overlay.py publish "$R_LIBS" "$out" "$publication"

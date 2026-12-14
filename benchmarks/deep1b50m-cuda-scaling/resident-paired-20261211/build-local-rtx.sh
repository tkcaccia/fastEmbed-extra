#!/usr/bin/env bash
set -euo pipefail
bundle=$1
build_id=${2:-build-a1}
arch=${3:-86 120}
if [[ ! ( $build_id == build-a1 && $arch == '86 120' ) &&
      ! ( $build_id =~ ^build-h200-(a([2-9]|[1-9][0-9]+)|[0-9a-f]{12})$ &&
          $arch == 90 ) &&
      ! ( $build_id =~ ^build-blackwell-[0-9a-f]{12}$ && $arch == 120 ) ]]; then
    echo 'Unexpected build identity or CUDA architecture' >&2
    exit 2
fi
work=/tmp/fastembedr-scaling-runtime
out=$work/publication
publication=/results/deep1b50m-cuda-scaling/$build_id
prefix=$work/r
input=/data/base.mod10.100000000.fbin
test ! -e "$out"
mkdir -p "$out" "$work/source"
exec > >(tee "$out/build.log") 2>&1
trap 'code=$?; date -u +%FT%TZ; printf "local_exit=%s\n" "$code"; exit "$code"' EXIT
cd "$bundle"
sha256sum -c SHA256SUMS
cp source-lock.tsv SHA256SUMS "$out/"
if [[ -f source-overlays.sha256 ]]; then
    cp source-overlays.sha256 "$out/"
fi
for pkg in gpuinfo faissR fastEmbedR; do
    tar -xzf "$pkg-source.tar.gz" -C "$work/source"
    test -s "$work/source/$pkg/DESCRIPTION" || {
        echo "Source archive must contain $pkg/DESCRIPTION" >&2
        exit 1
    }
done
export CUDA_VISIBLE_DEVICES="" CONDA_OVERRIDE_CUDA=12.9 MAKEFLAGS=-j2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mamba create -y -p "$prefix" --file "$bundle/locks/conda-lock.txt" > "$out/dependencies.log" 2>&1 || {
    tail -n 70 "$out/dependencies.log"
    exit 1
}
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
"$CUDA_HOME/bin/nvcc" --version
"$CUDAHOSTCXX" --version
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
if [[ $build_id == build-blackwell-* ]]; then
    export FAISSR_REQUIRE_FAISS=1 FAISSR_USE_CUVS_COMPACT=1
    "$CUDA_HOME/bin/nvcc" --list-gpu-arch | grep -Fxq compute_120
fi
export FASTEMBEDR_USE_CUDA=1 FASTEMBEDR_REQUIRE_CUDA=1
export FASTEMBEDR_USE_NCCL=1
export FASTEMBEDR_CUDA_ARCH="$arch"
for archive in Rcpp_1.1.2.tar.gz float_0.3-4.tar.gz jsonlite_2.0.0.tar.gz; do
    R CMD INSTALL -l "$R_LIBS" "$bundle/$archive" \
        > "$out/$archive-install.log" 2>&1 || {
        tail -n 90 "$out/$archive-install.log"
        exit 1
    }
done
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
if [[ $build_id == build-blackwell-* ]]; then
    Rscript --vanilla -e 'library(fastEmbedR);
        stopifnot(faissR:::file_cagra_compact_supported_cpp(),
            exists("repair_embedding_neighbors", asNamespace("fastEmbedR"),
                inherits = FALSE))' > "$out/blackwell-build-check.log"
fi
(cd "$prefix" && sha256sum lib/R/library/{gpuinfo,faissR,fastEmbedR}/libs/*.so)     > "$out/library.sha256"
cp "$out/library.sha256" "$out/source-lock.tsv" "$prefix/"
if [[ -f "$out/source-overlays.sha256" ]]; then
    cp "$out/source-overlays.sha256" "$prefix/"
fi

reference=/results/deep1b50m-cuda-scaling/build-h200-ce5d08c24ba4
test -s "$reference/verified-publication.json"
for name in input.json input-evaluation.f32; do
    cp "$reference/$name" "$out/$name"
    cp "$out/$name" "$prefix/$name"
done
(cd "$out" && printf '%s\n' '506b0f59e0c7bf8779ef93c42addfc00dbb70dc8687e2a3ee62f1964e9a14bc7  input.json' 'a781d5a873e803fee5c0bf038474796ffff1ea3aec4307e2d67a781706749a6e  input-evaluation.f32' | sha256sum --strict -c -)
local_archive=/tmp/native-runtime-compatible
mkdir "$local_archive"
tar -C "$work" -cf "$local_archive/runtime.tar" r
(cd "$local_archive" && sha256sum runtime.tar > runtime.sha256)
cp "$out"/{source-lock.tsv,input.json,library.sha256} "$local_archive/"
printf '0\n' > "$local_archive/exit-code"
printf 'HF_NATIVE_RTX_RUNTIME_LOCAL_COMPLETE\n'

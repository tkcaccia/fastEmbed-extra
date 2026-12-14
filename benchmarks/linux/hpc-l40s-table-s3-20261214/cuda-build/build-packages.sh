#!/usr/bin/env bash
set -euo pipefail

cd /opt/cagra-build-input
sha256sum -c package.sha256
export PATH="/opt/r46/bin:/opt/conda/bin:$PATH"
export R_LIBS=/opt/cagra-library R_ENVIRON_USER=/dev/null R_PROFILE_USER=/dev/null
export LD_LIBRARY_PATH="/opt/conda/lib:/opt/conda/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export CPATH="/opt/conda/targets/x86_64-linux/include:/opt/conda/include:${CPATH:-}"
export LIBRARY_PATH="/opt/conda/targets/x86_64-linux/lib:/opt/conda/lib:${LIBRARY_PATH:-}"
export CUDA_HOME=/opt/conda CUVS_HOME=/opt/conda NCCL_HOME=/opt/conda
export FAISSR_FAISS_SOURCE=bundled FAISSR_REQUIRE_FAISS=1
export FAISSR_USE_CUDA=1 FAISSR_REQUIRE_CUDA=1 FAISSR_CUDA_ARCH=89
export FAISSR_USE_CUVS=1 FAISSR_REQUIRE_CUVS=1 FAISSR_SKIP_CUDA_RUNTIME_CHECK=1
export FASTEMBEDR_USE_CUDA=1 FASTEMBEDR_REQUIRE_CUDA=1 FASTEMBEDR_CUDA_ARCH=89
export FASTEMBEDR_USE_NCCL=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MAKEFLAGS=-j2

mkdir /opt/cagra-library /opt/cagra-manifest
cp source-lock.tsv package.sha256 verify.R /opt/cagra-manifest/
for pkg in gpuinfo faissR fastEmbedR; do
    tar -xzf "$pkg-source.tar.gz"
    if [[ $pkg == fastEmbedR && -f candidate.patch ]]; then
        (cd source/fastEmbedR && git apply --check /opt/cagra-build-input/candidate.patch &&
            git apply /opt/cagra-build-input/candidate.patch)
    fi
    if ! R CMD INSTALL --preclean --library="$R_LIBS" "source/$pkg" \
        > "/opt/cagra-manifest/$pkg-build.log" 2>&1; then
        tail -n 80 "/opt/cagra-manifest/$pkg-build.log"
        exit 1
    fi
    tail -n 3 "/opt/cagra-manifest/$pkg-build.log"
done
Rscript --vanilla /opt/cagra-manifest/verify.R \
    > /opt/cagra-manifest/verify.log 2>&1 || {
    cat /opt/cagra-manifest/verify.log
    exit 1
}
cd /
rm -rf /opt/cagra-build-input

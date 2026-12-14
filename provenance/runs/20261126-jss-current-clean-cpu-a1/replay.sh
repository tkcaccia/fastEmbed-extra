#!/usr/bin/env bash
set -euo pipefail
work=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
date -u +%FT%TZ > "$work/start.utc"
finish() {
    local code=$?
    printf '%s\n' "$code" > "$work/exit-status.txt"
    date -u +%FT%TZ > "$work/end.utc"
}
trap finish EXIT
cd "$work"
export R_LIBS="$work/lib" R_LIBS_USER="$work/lib" TMPDIR="$work/tmp"
export R_ENVIRON_USER=/dev/null R_PROFILE_USER=/dev/null TZ=UTC
export MAKEFLAGS=-j2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' FAISSR_FAISS_SOURCE=bundled FAISSR_REQUIRE_FAISS=1
export FAISSR_USE_CUDA=0 FAISSR_REQUIRE_CUDA=0 FAISSR_USE_CUVS=0 FAISSR_REQUIRE_CUVS=0
export FASTEMBEDR_USE_CUDA=0 FASTEMBEDR_REQUIRE_CUDA=0 FASTEMBEDR_USE_NCCL=0
unset LD_PRELOAD LD_LIBRARY_PATH
(cd inputs && sha256sum -c --strict --quiet package.sha256 && sha256sum -c --strict --quiet dependencies.sha256)
for dependency in Rcpp_1.1.2 float_0.3-4 jsonlite_2.0.0; do
    /usr/bin/R CMD INSTALL --preclean --library="$work/lib" "inputs/$dependency.tar.gz" \
        > "$work/logs/$dependency.log" 2>&1
done
for package in gpuinfo faissR fastEmbedR; do
    tar -xzf "inputs/$package-source.tar.gz"
    /usr/bin/R CMD INSTALL --preclean --library="$work/lib" "source/$package" \
        > "$work/logs/$package.log" 2>&1
done
sha256sum lib/{gpuinfo,faissR,fastEmbedR}/libs/*.so > native-libraries.sha256
/usr/bin/Rscript --vanilla -e '
    packages <- c("gpuinfo", "faissR", "fastEmbedR", "Rcpp", "float", "jsonlite")
    stopifnot(all(dirname(find.package(packages)) == normalizePath(Sys.getenv("R_LIBS"))))
    stopifnot(!isTRUE(faissR::cuvs_available()))
    for (pkg in packages) cat(pkg, as.character(packageVersion(pkg)), "\n")
' > library-check.txt
/usr/bin/time -f 'process_elapsed_s=%e\nprocess_max_rss_kib=%M' -o resources.txt \
    /usr/bin/Rscript --vanilla example/reproduce-cpu.R example/fit-precomputed.R \
    > stdout.txt 2> stderr.txt

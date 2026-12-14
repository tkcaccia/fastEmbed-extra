#!/usr/bin/env bash
# Prepare an isolated, source-locked library before a new benchmark cohort.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo 'Usage: install-latest-main.sh NEW_ABSOLUTE_ROOT cpu|cuda|metal' >&2
  exit 2
fi
root=$1
backend=$2
if [[ "$root" != /* || -e "$root" ||
      ! "$backend" =~ ^(cpu|cuda|metal)$ ]]; then
  echo 'Use a new absolute root and cpu, cuda, or metal backend.' >&2
  exit 2
fi
if [[ "$backend" == metal && "$(uname -s)" != Darwin ]] ||
   [[ "$backend" == cuda && "$(uname -s)" != Linux ]]; then
  echo 'Requested backend is unavailable on this operating system.' >&2
  exit 2
fi
if [[ "$(uname -s)" == Darwin &&
      "$root" != /Users/silvanopiazza/Documents/Stefano/* ]]; then
  echo "Mac project writes must stay under Silvano's Stefano directory." >&2
  exit 2
fi

r_bin=${R_BIN:-R}
rscript_bin=${RSCRIPT_BIN:-Rscript}
command -v git >/dev/null
command -v "$r_bin" >/dev/null
command -v "$rscript_bin" >/dev/null
mkdir -p "$root/source" "$root/lib" "$root/logs"
printf 'package\tcommit\n' > "$root/source-commits.tsv"
for package in gpuinfo faissR fastEmbedR; do
  if [[ -n "${SOURCE_ROOT:-}" ]]; then
    test -d "$SOURCE_ROOT/$package/.git"
    test -z "$(git -C "$SOURCE_ROOT/$package" status --porcelain)"
    cp -R "$SOURCE_ROOT/$package" "$root/source/$package"
  else
    git clone --quiet --depth 1 --branch main \
      "https://github.com/tkcaccia/$package.git" \
      "$root/source/$package"
  fi
  commit=$(git -C "$root/source/$package" rev-parse HEAD)
  test -z "$(git -C "$root/source/$package" status --porcelain)"
  printf '%s\t%s\n' "$package" "$commit" \
    >> "$root/source-commits.tsv"
done

dependency_libs=$("$rscript_bin" -e \
  'cat(paste(.libPaths(), collapse = .Platform$path.sep))')
export R_LIBS="$root/lib:$dependency_libs"
export R_LIBS_USER="$root/lib:$dependency_libs"
export R_PROFILE_USER=/dev/null
export R_ENVIRON_USER=/dev/null
export MAKEFLAGS=-j2
if [[ "$backend" == cuda ]]; then
  : "${FAISS_HOME:?CUDA installation requires a GPU-enabled FAISS_HOME}"
  export FAISSR_FAISS_SOURCE=system
  export FAISSR_USE_CUDA=1
  export FAISSR_REQUIRE_CUDA=1
  export FASTEMBEDR_USE_CUDA=1
  export FASTEMBEDR_REQUIRE_CUDA=1
else
  export FAISSR_USE_CUDA=0
  export FAISSR_USE_CUVS=0
  export FASTEMBEDR_USE_CUDA=0
fi
for package in gpuinfo faissR fastEmbedR; do
  if ! "$r_bin" CMD INSTALL --preclean --library="$root/lib" \
      "$root/source/$package" \
      >"$root/logs/$package.stdout" \
      2>"$root/logs/$package.stderr"; then
    echo "Installation failed for $package; see $root/logs." >&2
    exit 1
  fi
done

BENCHMARK_INSTALL_ROOT="$root" BENCHMARK_BACKEND="$backend" \
  "$rscript_bin" --vanilla -e '
  root <- normalizePath(Sys.getenv("BENCHMARK_INSTALL_ROOT"),
    mustWork = TRUE)
  lib <- file.path(root, "lib")
  packages <- c("gpuinfo", "faissR", "fastEmbedR")
  paths <- vapply(packages, find.package, character(1),
    lib.loc = lib)
  stopifnot(all(dirname(normalizePath(paths)) == lib))
  backend <- Sys.getenv("BENCHMARK_BACKEND")
  if (backend == "cuda") {
    stopifnot(isTRUE(faissR::cuda_available()),
      isTRUE(faissR::faiss_gpu_available()),
      isTRUE(fastEmbedR:::embedding_cuda_available_cpp()))
  }
  if (backend == "metal") {
    stopifnot(isTRUE(fastEmbedR:::fastembedr_metal_knn_available()),
      isTRUE(fastEmbedR:::embedding_metal_available_cpp()))
  }
  write.table(data.frame(package = packages, path = paths,
    version = vapply(packages, function(x)
      as.character(packageVersion(x, lib.loc = lib)), "")),
    file = file.path(root, "installed-packages.tsv"),
    sep = "\t", row.names = FALSE, quote = FALSE)
  capture.output(sessionInfo(),
    file = file.path(root, "sessionInfo.txt"))
'
printf '%s\n' "$backend" > "$root/requested-backend.txt"
printf '%s\n' 'INSTALL_PASS' > "$root/install-status.txt"

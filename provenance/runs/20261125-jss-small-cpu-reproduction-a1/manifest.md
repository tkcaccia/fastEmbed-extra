# Small CPU reproduction from a clean package installation

The reproduction passed on x86-64 Ubuntu 22.04.5 LTS with R 4.6.0.
It built gpuinfo, faissR and fastEmbedR from the recorded GitHub main
revisions in a fresh R library. faissR compiled its bundled CPU FAISS
1.11.0. The build and runtime used no CUDA or Metal kernels. The
[installed build receipt](installed-build.txt) identifies the loaded
package versions and the [source lock](source-lock.tsv) pins their exact
commits.

The script generates 192 rows with eight float32 features and uses at
most two CPU workers. Resident and file-backed KNN both achieved recall@30
of 1 against an independent dense Euclidean search. The two rank-two
PCA loading subspaces agreed with a dense reference. The file-backed PCA
example reads five bounded score rows and prints its resource metadata.
Leiden and Louvain consumed the same prepared graph. The resident and
file-backed t-SNE and UMAP fits reused the same neighbor IDs and distances,
with zero KNN time inside their embedding calls. This is a small
reproduction of the interfaces and timing boundary.
[Captured output and sessionInfo()](stdout.txt) · [Standard error](stderr.txt)

## Install the frozen Linux CPU build

Use R 4.6 or later, `float`, Rcpp 1.1.0 or later, Git, GNU make, a
C++20 compiler, Fortran, OpenMP, and complete LP64 BLAS and LAPACK
development libraries. Run from the companion repository root. The shell
puts the new library in a temporary directory and keeps your existing R
libraries available for dependencies.

```bash
set -euo pipefail
run=communication/runs/20261125-jss-small-cpu-reproduction-a1
work=$(mktemp -d)
mkdir -p "$work/lib" "$work/source"
export R_LIBS="$work/lib${R_LIBS:+:$R_LIBS}"
export R_ENVIRON_USER=/dev/null R_PROFILE_USER=/dev/null TZ=UTC
export MAKEFLAGS=-j2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' FAISSR_FAISS_SOURCE=bundled FAISSR_REQUIRE_FAISS=1
export FAISSR_USE_CUDA=0 FAISSR_USE_CUVS=0 FASTEMBEDR_USE_CUDA=0
while IFS=$'\t' read -r package revision; do
    checkout="$work/$package-checkout"
    git init -q "$checkout"
    git -C "$checkout" fetch -q --depth 1 "https://github.com/tkcaccia/$package.git" "$revision"
    test "$(git -C "$checkout" rev-parse FETCH_HEAD)" = "$revision"
    git -C "$checkout" archive --prefix="source/$package/" "$revision" | tar -xf - -C "$work"
    R CMD INSTALL --preclean --library="$work/lib" "$work/source/$package"
done < "$run/source-lock.tsv"
ctl=benchmarks/linux/jss-memory-aware-20261124
Rscript --vanilla "$ctl/reproduce-cpu.R" "$ctl/fit-precomputed.R"
```

The [build summary](build-summary.txt), [source hashes](packages.sha256),
[native library hashes](libraries.sha256), and [exit status](exit-status.txt)
record the verified installation and run. Timings and process RSS in
[the local receipt](resources.txt) describe this reproduction only.

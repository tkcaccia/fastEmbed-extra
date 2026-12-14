# Reproduce the current release on a clean Linux CPU build

The six-package installation and the 192-row reviewer example
passed on Ubuntu 22.04 with R 4.6.0. The fresh library used the
three GitHub main package commits in [source-lock.tsv](source-lock.tsv)
and Rcpp 1.1.2, float 0.3-4, and jsonlite 2.0.0. faissR compiled
the bundled CPU FAISS library. fastEmbedR reported a CPU-only build.
All six packages loaded from the new library. The recorded dynamic
dependencies of the three native libraries had no CUDA, cuVS, or NCCL
entries.
[Build logs](build-logs.tar.gz) · [Build identity](library-check.txt) ·
[Dynamic libraries](dynamic-links.txt)

Resident and file-backed KNN both measured recall@30 of 1 against
dense Euclidean search. Rank-two PCA passed the loading subspace
check in each storage route. The file-backed PCA example read
five score rows and reported its backend and resources. Leiden
and Louvain reused one prepared graph. The two storage routes for
UMAP and t-SNE used the same neighbor IDs and float32 distances,
with zero KNN time inside either embedding call.
[Console output and `sessionInfo()`](stdout.txt) · [Console diagnostics](stderr.txt)

The installation and example used at most two logical CPUs at
low priority. The active Linux file-backed KNN timing overlapped
this small CPU reproduction window. Its start and end records are
saved for the workstation timing audit. The recorded example time
and RSS describe the generated fixture only.

## Reproduce on Linux

Use the [release bundle recipe](../20261126-current-release-image-h200-bundles-a1/manifest.md)
to create `STAGE` with the checked package archives and dependencies.
Use R 4.6, a C++20 compiler, GNU make, Fortran, OpenMP and LP64 BLAS
and LAPACK development libraries. The recorded script used the
Ubuntu R executables under `/usr/bin`. Run from the companion root.

```sh
run=communication/runs/20261126-jss-current-clean-cpu-a1
(cd "$run" && sha256sum -c --strict SHA256SUMS)
sha256sum -c --strict "$run/script-inputs.sha256"
work=$(mktemp -d)
mkdir "$work"/lib "$work"/logs "$work"/tmp "$work"/inputs "$work"/example
cp "$STAGE"/hpc-source/{source-lock.tsv,package.sha256,*-source.tar.gz} "$work/inputs/"
cp "$run/dependencies.sha256" "$work/inputs/"
cp "$STAGE"/h200-build/{Rcpp_1.1.2,float_0.3-4,jsonlite_2.0.0}.tar.gz "$work/inputs/"
ctl=benchmarks/linux/jss-memory-aware-20261124
cp "$ctl/"{reproduce-cpu.R,fit-precomputed.R} "$work/example/"
cp "$run/replay.sh" "$work/"
bash "$work/replay.sh"
```

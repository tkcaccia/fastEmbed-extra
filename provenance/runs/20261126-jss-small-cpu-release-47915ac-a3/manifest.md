# Reproduce the public CPU workflows on fastEmbedR 47915ac

The generated 192-row example passed on Linux with R 4.6.1.
Resident and file-backed KNN both achieved recall@30 of 1 against
independent dense Euclidean search. Both rank-two PCA loading subspaces
agreed with the dense reference to the printed precision. The example
also read five file-backed PCA score rows and printed the returned
backend and resource fields. Leiden and Louvain used the same prepared
graph. Resident and file-backed t-SNE and UMAP consumed the same
neighbor IDs and float32 distances, with zero KNN time in the embedding
calls. The example used at most two CPU workers.
[Output and sessionInfo()](stdout.txt) · [Standard error](stderr.txt)

The [source lock](source-lock.tsv) identifies gpuinfo, faissR, and
fastEmbedR. The latter is the archived CPU candidate whose only
difference from the earlier source is the exact released patch
at `47915ac76b03d663a45b01234b14a269cd026444`. The
[build and source equivalence receipts](../20261126-umap-streamed-orthogonalization-release-a1/manifest.md)
give the baseline, patch, and compiler environment. The replay verified
the installed native libraries before launching R with CUDA hidden.
The wall time and peak RSS in [the execution receipt](resources.txt)
describe the small reproduction with concurrent workstation activity.

## Replay on Linux

Install the exact package revisions in `source-lock.tsv` using the
[clean CPU installation procedure](../20261125-jss-small-cpu-reproduction-a1/manifest.md).
Substitute this run's source lock for the earlier one and expose the
new R library through `R_LIBS`. From the companion repository root,
check the example and its supplied-graph helper before running:

```bash
run=communication/runs/20261126-jss-small-cpu-release-47915ac-a3
(cd "$run" && sha256sum -c --strict SHA256SUMS)
sha256sum -c --strict "$run/script-inputs.sha256"
ctl=benchmarks/linux/jss-memory-aware-20261124
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
Rscript --vanilla "$ctl/reproduce-cpu.R" "$ctl/fit-precomputed.R"
```

The replay fails if recall, PCA subspace agreement, output layout,
graph reuse, or selected CPU backends fail the example's checks.
The [native library checksums](native-libraries.sha256) and
[compiler image checksum](compiler-image.sha256) identify the
specific binaries used for the recorded execution.

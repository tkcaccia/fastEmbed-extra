# Replay the resident CPU example on the pinned package release

The Linux fixture used the installation from the
[CUDA selector qualification](../20261126-cuda-reference-shards-release-a3/manifest.md)
and matched all three installed-library hashes. CUDA visibility was
empty, and the process was bound to two CPU cores. The output records
resident faissR KNN, PCA, t-SNE, UMAP, Leiden, Louvain, and landmark UMAP
on the built-in iris data, with the actual CPU routes and R session
information. It verifies shape and finite output throughout the
example. The installation was built with CUDA support.

Two preliminary fixture failures are retained. The hidden-device
probe raised the expected CUDA detection error in the CPU process.
A two-core clustering request with one restart also triggered the
worker admission check. The published iris example now requests a
one-core Leiden fit explicitly. The wrapper uses one clustering worker
and up to two for the other CPU calls. This preserves the sample's
single-run clustering setup even when `options(n.cores = 2L)` is set.

## Replay

Use the packages and libraries identified in `source-lock.tsv` and
`libraries.sha256`. The fixture uses the R library path supplied as
the sole argument to `run.R`. Set `R_LIBS` to that installation and
make its recorded dependencies available. Run the following with
the working directory set to this record.

```sh
sha256sum -c --strict SHA256SUMS
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    Rscript --vanilla run.R "$R_LIBS"
gzip -dc session-and-output.txt.gz
```

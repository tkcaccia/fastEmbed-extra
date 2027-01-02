# Table S8 · Indexing ten billion logical rows

The table concerns **selected operations**. The test asks whether the
code reaches the intended rows and computes the expected values there.
It does not allocate ten billion observations in physical memory, train
a full index, run a full PCA or produce a full embedding.

## Run the checks

Use 64-bit Linux with a C++17 compiler, Bash, GNU coreutils, Python 3.10
or later and R. Use a local scratch directory that supports sparse files
of at least 2.4 TB **logical** length. The process needs enough virtual
address space to map these files. It writes only selected pages. The
runner verifies sparse allocation, creates a private temporary directory,
limits CPU concurrency to two threads and hides CUDA devices. An ordinary
CPU workstation is sufficient. Do not run this on an HPC login node.

Install [faissR 0.1.3](https://github.com/tkcaccia/faissR/tree/897223468e82aa562c52322a65bc9dedecddaa9e)
and [fastEmbedR 0.2.0](https://github.com/tkcaccia/fastEmbedR/tree/67c2c84628cbeaf83021a5d3680de152e760fb6a)
as in the [Linux example](../../../manuscript/jss/replication/README.md).
The R checks use internal interfaces and require those versions. A separate
source checkout supplies the C++ implementations. Starting in the root
of fastEmbed-extra, run these commands with a fresh checkout destination.

```sh
git clone https://github.com/tkcaccia/fastEmbedR.git ../fastEmbedR-s8
git -C ../fastEmbedR-s8 checkout --detach 67c2c84628cbeaf83021a5d3680de152e760fb6a
bash benchmarks/publication-20270102/indexing/run.sh ../fastEmbedR-s8
```

The runner checks the [source hashes](source.sha256) before compiling
the two CPU tests. It uses the R packages in the current library search
path. Use R_LIBS to select a clean installation. The source hashes cover
the relevant C++ files. Identical version numbers alone cannot verify a
locally installed binary.

## What passes

- [KNN and PCA](check_files.R) write the final rank-30 graph row after
  299,999,999,970 logical edges and read it through both graph interfaces.
  The script also searches a small 64-row reference using scattered and
  contiguous query IDs. The CUDA planner receives simulated 24 GiB host
  and 12 GiB GPU budgets and selects 1,000 shards of ten million rows.
  It performs no GPU search. CPU PCA resumes covariance and projection
  for the final eight rows of two- and three-column inputs, in both
  streamed and mapped storage. The prefix is analytically known.
- [t-SNE](check_tsne.cpp) compares the CPU attraction on the last row
  against a double-precision calculation in two and three dimensions.
  The test includes incoming, outgoing and reciprocal neighbors. An
  access to an unmapped page fails the test. Small floating-point
  differences can depend on compiler arithmetic.
- [UMAP](check_umap.py) checks 2D and 3D attractive and repulsive updates,
  negative sampling and guard rows at 10,000,000,000 and 10,000,032,768
  logical rows. It compiles the relevant routines from the package
  sources for this standalone check. The independent driver checks all
  nine guards around the selected indices and their 32-bit aliases. For
  the additional 17,179,869,201-row address check outside Table S8, run
  `python3 -IB benchmarks/publication-20270102/indexing/check_umap.py ../fastEmbedR-s8 --extra`
  with the same source checkout.

The [published values](../summaries/index-components.csv) are retained
separately. No measurement from a new environment overwrites them.

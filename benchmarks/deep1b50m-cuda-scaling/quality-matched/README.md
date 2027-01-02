# Matched UMAP quality diagnostic for Figure 6

The published scaling comparison allowed each workflow to build a different neighbour graph. This companion experiment asks how much of a quality difference persists with **identical input neighbours and initial coordinates**. It does not replace the 50-million-row scaling comparison.

See the [50M CUDA checkpoint diagnostic](corner/README.md) for the separate analysis of 42 coincident points in a file-backed fit. The offline check uses only the Python standard library.

## Run

Use the same source-locked CUDA builds of faissR and fastEmbedR as the scaling tests. Keep the package build receipt and the hashes of these scripts with each result. The R environment needs float and jsonlite. The [RAPIDS lock](../resident-paired-20261211/runtime/recovery/locks/rapids-lock.txt) includes cuML 26.06.00, CuPy 14.1.1, NumPy 2.4.6 and SciPy 1.16.3. Its [cuML estimator](https://github.com/rapidsai/cuml/blob/v26.06.00/python/cuml/cuml/manifold/umap/umap.pyx) accepts supplied coordinates and KNN arrays. Select a single visible GPU for this diagnostic. The enclosing job can use additional GPUs for the separate scaling tests.

```sh
export QUALITY_PYTHON=/opt/conda/bin/python
export RAPIDS_PYTHON=/opt/conda/bin/python
CUDA_VISIBLE_DEVICES=0 bash run.sh /data/stride10.fbin 131075 /work/new-quality-run
```

Use an existing parent directory and a fresh output name. The input is the same ordered Deep1B prefix as the scaling run, with a little-endian fbin header and 96 float32 columns. The script reads only the requested prefix, between 2,000 and one million rows. The pilot deliberately stays small to allow exporting both weighted graphs. A separate cuML executable wrapper can supply the RAPIDS image when R runs on the host. All paths must then refer to the same files in each environment. `RSCRIPT` optionally specifies the Rscript executable.

Keep `receipts/` including its SHA-256 manifest and the wrapper's process exit status. The larger intermediate graphs and layouts in `scratch/` are local. The diagnostic uses an internal R entry point to compare the same coordinated optimizer on two supplied graphs. Ordinary users can call the public UMAP interface.

For a CPU-only integration check on a small prefix, set `HOST_TEST_ONLY=1` and choose 2,000 to 4,096 rows. This checks the exact KNN adapter, repair, native graph export, membership reconstruction, score identity and file handling. It does not run either CUDA optimizer. The Python unit checks run with `python3 -Bs -m unittest test_quality.py` in this directory.

## What each comparison tests

1. Build one rank-30 CAGRA graph with NN-descent. Check that each row contains 30 distinct, non-self neighbours and nondecreasing Euclidean distances. Check a fixed set of 128 source rows against the original features. Apply the same one-slot duplicate repair as the Figure 6 UMAP workflow. Repeat the comparison on the repaired graph only if any entries changed.
2. Generate the same type of start as the integrated RAPIDS test, using a seed of 42 and two float32 coordinates drawn uniformly from −10 to 10. Both arms receive those bytes. This excludes spectral initialization. The controls are 200 epochs, minimum distance 0.1, spread 1, learning rate 1, repulsion 1 and five negative samples. Equal seeds do not imply equal draws across implementations.
3. Compare fastEmbedR's coordinated CUDA optimizer on its native fuzzy graph with cuML from the same KNN. Append no neighbours to the logical graph. cuML receives a physical self column first, followed by the exact same 30 IDs and distances. The audit checks the retained payload where the estimator exposes it.
4. Export the public cuML fuzzy graph as canonical CSR and pass it to the same coordinated fastEmbedR optimizer. Comparing native versus replay holds the optimizer fixed while changing its weighted input. Comparing cuML versus replay still includes differences in internal graph trimming, order, schedules and sampling. The recorded values do not establish an optimizer-only cost or causal mechanism. If cuML does not expose the fuzzy graph, the two primary layouts still receive scores and the replay receipt records the limitation.
5. Compare trustworthiness, continuity and overlap at 10, 30 and 100 neighbours within a fixed set of 2,000 rows. Ties use input row order, and the query point is excluded. Trustworthiness penalizes misplaced neighbours introduced by the layout. Continuity penalizes original neighbours pushed far apart. Overlap counts retained neighbours. Scores are within-sample estimates. They do not measure full-data KNN retrieval recall. A single fit cannot establish variation across seeds.

## Interpreting the weights and updates

The [cuML smooth-neighbourhood solver](https://github.com/rapidsai/cuml/blob/v26.06.00/cpp/src/umap/fuzzy_simpl_set/naive.cuh) evaluates its target with the physical width, including self. The fastEmbedR membership solver uses the non-self width. Thus log₂(31) and log₂(30) can yield slightly different weights on the same neighbours. On up to 1,024 sampled sources, the diagnostic independently solves both bandwidth equations and compares the predictions with each exported graph. It uses shared one-way links because their fuzzy union is the original directed membership. It excludes zero-distance source neighbourhoods and infeasible targets. The reported error includes numerical differences and bandwidth floors. An error difference alone says nothing about final quality.

In the coordinated fastEmbedR implementation attraction acts on both endpoints and negative samples move the source. Each edge reads the epoch's starting coordinates and contributes to one accumulated update. In the [cuML 26.12 parallel implementation](https://github.com/rapidsai/cuml/blob/v26.12.00/cpp/src/umap/simpl_set_embed/optimize_batch_kernel.cuh) used for the earlier integrated comparison, the specialized kernel advances a local source coordinate during an edge's positive and negative steps. Its random generator, self-exclusion logic and schedule differ. The [cuML driver](https://github.com/rapidsai/cuml/blob/v26.12.00/cpp/src/umap/simpl_set_embed/algo.cuh) can also subdivide an epoch in deterministic mode on graphs with hubs. These are possible explanations to test. The 26.06 diagnostic and the 26.12 historical control must be identified separately.

For the optional historical rescore, supply an existing verified pair with matching input and layout hashes. This changes only the evaluation sample.

```sh
python3 -Bs quality.py historical /data/stride10.fbin 1000000 /work/empty-existing-folder /data/verified-pair
```

The four-card qualification passes an audited one-GPU CAGRA result to
`native.R` through `COMMON_KNN`. This local RDS contains `ids` and
`distances` for exactly the input prefix. In that mode the time labeled
`knn_seconds` measures loading the graph. Obtain actual build and search
times from the separate KNN receipts. Read the [paired result](../compute-qualification/FOUR-GPU.md)
for the graph replay and the limitations of the evaluation panel.

The [local-update diagnostic](local-updates/README.md) compares one and four
synchronized updates with two alternatives that defer remote contributions.
It checks the complete one-card coordinates before comparing quality across
card counts.

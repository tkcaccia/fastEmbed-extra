# Benchmark entry points

## Manuscript results

The [benchmark index](publication-benchmarks.csv) links each numbered display to its
runbook, executable recipe and compact evidence. Run
`python3 -B benchmarks/check-publication-benchmarks.py --links` from the
repository root to check the links and print the individual entries.
For a publication build, add `--build-dir` with the directory containing
`fastEmbedR_JSS.aux` and `fastEmbedR_JSS_supplement.aux`. The check also
matches the index against the labels and numbers emitted by LaTeX.

| Display | Reproduction guide |
| --- | --- |
| Article Table 1 | [Dataset acquisition and preparation](../DATASETS.md) |
| Article Table 2 and Figure 1 | [Deep1B one-billion-row results and density plots](deep1b-1b-embeddings/repaired-ada-20261211/README.md) |
| Article Figures 2 and 3 | [Linux and macOS Deep1B size scaling](workstation-deep1b-embedding-scaling-20261214/README.md) |
| Article Table 3 and Supplementary Table S1 | [Software references and API contracts](api-and-software.md) |
| Article Figures 4 and 5, Supplementary Figure S2 and Table S2 | [Ada CPU comparison including the Macosko retina recall audit](linux/ada-table-s2-same-fit-recall-20261214/README.md) · [Bounded A4 replay](linux/ada-table-s2-same-fit-recall-20261214/a4/README.md) |
| Article Figure 6 | [Resident and file-backed GPU scaling](../manuscript/jss/replication/figure6-current/README.md) · [Integrated eight-GPU RAPIDS workflow](deep1b50m-cuda-scaling/rapids-integrated-8gpu/RESULTS.md) |
| Supplementary Table S3 | [L40S CUDA and cuML comparison](linux/hpc-l40s-table-s3-20261214/README.md) |
| Supplementary Table S4 | [Comparator protocol](../manuscript/jss/replication/supplement-evidence/s4-comparator-contract.csv) |
| Supplementary Table S5 | [Numerical evidence audit](numerical-validation.md) |
| Supplementary Table S6 and Figure S1 | [USPS fuzzy and binary UMAP](../provenance/runs/20261127-usps-umap-graphs-a1/manifest.md) |
| Supplementary Tables S7 and S8 | [Ada resident t-SNE and UMAP core-count scaling](linux/ada-embedding-core-scaling-20261214/README.md) |
| Supplementary Table S9 | [COIL-20 matched-input PCA and clustering](../manuscript/jss/replication/supplement-provenance.md) |

The [Section 4 worked example](worked-example-flow18/README.md) downloads
flow18 and generates the printed output and paired embedding panels.
The [paired Retina HNSW confirmation](linux/ada-retina-hnsw-confirmation-20261214/README.md)
replays the separate analysis discussed in Section 6.3.

Replaying a figure or table reads compact recorded evidence. A full rerun
starts the recorded methods with their pinned software, data and hardware.
The [replay guide](../manuscript/jss/replication/replay-map.md) documents both
the published timing boundaries and the checks on those clocks. The small
CPU replay in the [replication guide](../manuscript/jss/replication/README.md)
provides a regular-computer entry point.

Use the [public KNN graph entry point](shared/run-embedding-from-knn.R)
to run t-SNE or UMAP against a saved neighbor graph with a JSON case specification.

## Additional validation

The [file-backed UMAP check](deep1b50m-cuda-scaling/file-backed-umap/README.md)
compares one and two CUDA devices under restricted memory. It starts from
saved neighbors and recomputes the spectral initialization. Its timings
are separate from the one-, two-, four- and eight-card runs in Figure 6.

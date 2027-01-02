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
| Example Figure E1 | [Section 4 flow18 example](worked-example-flow18/README.md) |
| Article Table 1 | [Dataset acquisition and preparation](../DATASETS.md) |
| Article Table 2 and Figure 1 | [One-billion-row CUDA measurements and density panels](publication-20270102/README.md) |
| Article Figures 2 and 3 and Supplementary Table S11 | [Linux and macOS size series, including 50M](publication-20270102/summaries/workstations.csv) |
| Article Table 3 and Supplementary Table S1 | [Software references and API contracts](api-and-software.md) |
| Article Figures 4 and 5, Supplementary Figure S2 and Table S2 | [Four-core comparator timings](publication-20270102/summaries/cpu-comparison.csv) |
| Article Figure 6 | [Resident and file-backed GPU scaling](../manuscript/jss/replication/figure6-current/README.md) · [Separate integrated eight-GPU workflow](deep1b50m-cuda-scaling/rapids-integrated-8gpu/RESULTS.md) |
| Supplementary Table S3 | [CUDA archive and follow-up cohorts](publication-20270102/summaries/cuda-comparison.csv) |
| Supplementary Table S4 | [Comparator protocol](../manuscript/jss/replication/supplement-evidence/s4-comparator-contract.csv) |
| Supplementary Table S5 and Figure S1 | [Paired USPS fuzzy and binary UMAP fits](../manuscript/jss/replication/supplement-evidence/s6-manifest.md) |
| Supplementary Tables S6 and S7 | [Resident CPU t-SNE and UMAP scaling](publication-20270102/summaries/cpu-scaling.csv) |
| Supplementary Table S8 | [Ten-billion-row component checks](publication-20270102/summaries/index-components.csv) |
| Supplementary Table S9 and Figure S3 | [ImageNet affinity comparison](publication-20270102/summaries/imagenet.csv) |
| Supplementary Table S10 | [Paired support widths at perplexity 30](publication-20270102/summaries/matched-width.csv) |

The [January evidence guide](publication-20270102/README.md) gives
the commands, units, cohort definitions and limits on replay. A rendered
panel or checked summary uses existing measurements. An independent
performance rerun needs the original input, hardware and software.
The [replay map](../manuscript/jss/replication/replay-map.md) distinguishes
the January displays from older campaigns. The
[small CPU example](../manuscript/jss/replication/README.md) uses generated data.

Use the [public KNN graph entry point](shared/run-embedding-from-knn.R)
to run t-SNE or UMAP against a saved neighbor graph with a JSON case specification.

## Additional validation

The [file-backed UMAP check](deep1b50m-cuda-scaling/file-backed-umap/README.md)
compares one and two CUDA devices under restricted memory. It starts from
saved neighbors and recomputes the spectral initialization. Its timings
are separate from the one-, two-, four- and eight-card runs in Figure 6.

The [Retina HNSW check](linux/ada-retina-hnsw-confirmation-20261214/README.md),
[numerical checks](numerical-validation.md) and
[historical COIL-20 study](../manuscript/jss/replication/supplement-provenance.md)
are supplementary records. Their original table numbers refer to earlier editions.

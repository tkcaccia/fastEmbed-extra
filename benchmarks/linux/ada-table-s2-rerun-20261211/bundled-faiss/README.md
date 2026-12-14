# Table S2 rerun with bundled CPU Faiss

This runtime builds the three recorded [package commits](source-lock.tsv)
against the archived Table S2 image. It selects bundled native Faiss at
installation and verifies the installed faissR shared object's linkage
before admitting any benchmark. [COIL-20 diagnosis](../diagnostics/coil20-first-call/README.md)

Use the same data, 462-case plan and four bound physical cores as the
[Table S2 run](../README.md). The corrected build has its own launch
ledger. Results from the earlier Conda-linked overlay remain identified
by that run's own runtime lock.

## Build and submit

Assemble a runtime directory from `build.sbatch`, `build-in-image.sh`,
`runtime-env.sh`, `source-lock.tsv`, and `submit-benchmark.sh` here
and `ada-common.sh`, `base-image.tsv`, and `smoke.R` in the
[parent runtime recipe](../runtime/). Download the pinned source commits.
Build the faissR R source archive with `R CMD build --no-build-vignettes
--no-manual`. Stage the source tarballs as `gpuinfo.tar.gz`,
`faissR.tar.gz`, and `fastEmbedR.tar.gz`, and recompute the runtime
controls digests. The tracked manifest records the archive identities
used in this run.

Submit `build.sbatch RUNTIME RUNTIME_RESULTS` to Ada. Require a verified
terminal receipt, the bundled-native-Faiss marker, and the saved
`faissR.ldd`. The linker audit rejects a dynamic Faiss or MKL dependency.
The job also tests the resident CPU PCA and exact KNN entry points
inside the read-only overlay.

Set up a new `ada-table-s2-bundled-*` campaign with the
[parent benchmark runner](../runner/) and the verified input recipes.
Copy the new `source-lock.tsv` to the benchmark stage and regenerate
its sealed controls. Stage the qualification recipe and report recipe
as for the parent campaign. Run `submit-benchmark.sh CAMPAIGN
VERIFIED_RUNTIME ORIGINAL_INPUTS` from the Ada login node. It queues
the COIL-20 qualification and the remaining case matrix, then a
dependent report with the frozen slowdown criterion.

## Ada submission

Build [1753935](evidence/runtime-submission.tsv) completed with the
verified bundled Faiss configuration. [Linker receipt](evidence/runtime-results/build-1753935/faissR.ldd)

The [submission ledger](evidence/submission.tsv) records COIL-20
qualification 1753937, its audit 1753938 and the remaining 149 groups
in 1753939. [Report job 1753940](evidence/report-submission.tsv) collects
the audited timing and memory results and flags matched slowdowns.

## Audited COIL-20 results

Median seconds for the three audited seeds. All comparisons use the
same COIL-20 input, four physical cores, and the original fit boundaries.

| fastEmbedR method | Published bundled build | Earlier external build | Corrected bundled build |
| --- | ---: | ---: | ---: |
| PCA | 0.335 | 0.403 | 0.317 |
| t-SNE | 5.432 | 6.234 | 5.078 |
| Fuzzy UMAP | 1.113 | 1.934 | 1.115 |
| Binary UMAP | 1.421 | 2.223 | 1.339 |

[Matched medians](evidence/coil20-comparison.csv) · [Per-seed audit clocks](evidence/coil20-seeds.csv)
